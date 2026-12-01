use std::future::Future;
use std::process::Stdio;
use std::sync::{Arc, LazyLock};
use std::time::Duration;
use tokio::io::AsyncReadExt;
use tokio::process::{Child, Command};
use tokio::sync::Mutex;
use tokio::task::JoinHandle;
use tokio::time::timeout;

use crate::base::AppError;

use super::config::{AudioConfig, AUDIO_CONFIG};

#[derive(PartialEq)]
enum State {
    Idle,
    Recording,
}

const A113_CAPTURE_BITS_PER_SAMPLE: u16 = 32;

pub struct AudioRecorder {
    state: Arc<Mutex<State>>,
    arecord_thread: Arc<Mutex<Option<Child>>>,
    read_thread: Arc<Mutex<Option<JoinHandle<()>>>>,
}

static INSTANCE: LazyLock<AudioRecorder> = LazyLock::new(AudioRecorder::new);

impl AudioRecorder {
    fn new() -> Self {
        Self {
            state: Arc::new(Mutex::new(State::Idle)),
            arecord_thread: Arc::new(Mutex::new(None)),
            read_thread: Arc::new(Mutex::new(None)),
        }
    }

    pub fn instance() -> &'static Self {
        &INSTANCE
    }

    pub async fn stop_recording(&self) -> Result<(), AppError> {
        let mut state = self.state.lock().await;
        if *state == State::Idle {
            return Ok(());
        }

        if let Some(read_thread) = self.read_thread.lock().await.take() {
            read_thread.abort();
        }

        if let Some(mut arecord_thread) = self.arecord_thread.lock().await.take() {
            let _ = timeout(Duration::from_millis(100), arecord_thread.kill()).await;
        }

        *state = State::Idle;
        Ok(())
    }

    pub async fn start_recording<F, Fut>(
        &self,
        on_stream: F,
        config: Option<AudioConfig>,
    ) -> Result<(), AppError>
    where
        F: Fn(Vec<u8>) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<(), AppError>> + Send + 'static,
    {
        let mut state = self.state.lock().await;
        if *state == State::Recording {
            return Ok(());
        }

        let requested_config = config.unwrap_or_else(|| (*AUDIO_CONFIG).clone());
        let capture_config = capture_config_for_recording(&requested_config);

        // 录音监督任务：arecord 一旦退出或卡死，自动重新拉起，不再依赖服务端
        // 重新下发 start_recording（那条路径有竞态，可能被幂等短路成空操作，
        // 导致录音永久停摆直到重连/重启）。
        let read_thread = tokio::spawn(async move {
            let inst = AudioRecorder::instance();
            let bytes_per_sample = (capture_config.bits_per_sample.max(8) / 8) as usize;
            let bytes_per_frame = bytes_per_sample * capture_config.channels.max(1) as usize;
            let target_size = capture_config.buffer_size.max(1) as usize * bytes_per_frame;
            let read_size = capture_config.period_size.max(1) as usize * bytes_per_frame;

            let mut buffer = vec![0u8; read_size];

            loop {
                // 服务端已要求停止（stop_recording 先置 Idle，再 abort 本任务）
                if *inst.state.lock().await == State::Idle {
                    return;
                }

                let arecord = match spawn_arecord(&capture_config) {
                    Ok(c) => Some(c),
                    Err(e) => {
                        eprintln!("🔁 arecord 启动失败，1s 后重试: {e}");
                        None
                    }
                };
                let mut arecord = match arecord {
                    Some(c) => c,
                    None => {
                        tokio::time::sleep(Duration::from_secs(1)).await;
                        continue;
                    }
                };
                let mut stdout = match arecord.stdout.take() {
                    Some(s) => s,
                    None => {
                        eprintln!("🔁 arecord 无 stdout，1s 后重试");
                        tokio::time::sleep(Duration::from_secs(1)).await;
                        continue;
                    }
                };
                *inst.arecord_thread.lock().await = Some(arecord);

                let mut accumulated_data = Vec::with_capacity(target_size * 2);

                'read: loop {
                    match timeout(Duration::from_millis(500), stdout.read(&mut buffer)).await {
                        Ok(Ok(size)) if size > 0 => {
                            accumulated_data.extend_from_slice(&buffer[..size]);
                            while accumulated_data.len() >= target_size {
                                let data_to_send =
                                    accumulated_data.drain(..target_size).collect::<Vec<u8>>();
                                let data_to_send = transform_stream_chunk(
                                    data_to_send,
                                    &requested_config,
                                    &capture_config,
                                );
                                if !data_to_send.is_empty() {
                                    let _ = on_stream(data_to_send).await;
                                }
                            }
                        }
                        _ => break 'read,
                    }
                }

                // arecord 退出/卡死：清句柄，稍后自动重拉
                if let Some(mut c) = inst.arecord_thread.lock().await.take() {
                    let _ = timeout(Duration::from_millis(100), c.kill()).await;
                }
                if *inst.state.lock().await == State::Idle {
                    return;
                }
                eprintln!("🔁 arecord 已退出或卡死，1s 后自动重拉");
                tokio::time::sleep(Duration::from_secs(1)).await;
            }
        });

        self.read_thread.lock().await.replace(read_thread);

        *state = State::Recording;
        Ok(())
    }
}

fn capture_config_for_recording(requested: &AudioConfig) -> AudioConfig {
    let mut capture = requested.clone();
    if requested.bits_per_sample == 16 {
        capture.bits_per_sample = A113_CAPTURE_BITS_PER_SAMPLE;
    }
    capture
}

fn transform_stream_chunk(
    chunk: Vec<u8>,
    requested: &AudioConfig,
    capture: &AudioConfig,
) -> Vec<u8> {
    if requested.bits_per_sample != 16 || capture.bits_per_sample != A113_CAPTURE_BITS_PER_SAMPLE {
        return chunk;
    }
    convert_a113_s32_to_s16(&chunk)
}

fn convert_a113_s32_to_s16(chunk: &[u8]) -> Vec<u8> {
    if chunk.len() % 4 != 0 {
        return Vec::new();
    }

    let frame_count = chunk.len() / 4;
    let mut out = vec![0u8; frame_count * 2];

    for frame in 0..frame_count {
        let base = frame * 4;
        let sample = i32::from_le_bytes([
            chunk[base],
            chunk[base + 1],
            chunk[base + 2],
            chunk[base + 3],
        ]);
        // A113 PDM data lives in lower 24 bits of S32_LE: shift by 8 (not 16).
        let mapped = (sample >> 8).clamp(i16::MIN as i32, i16::MAX as i32) as i16;
        let out_base = frame * 2;
        out[out_base..out_base + 2].copy_from_slice(&mapped.to_le_bytes());
    }

    out
}

fn spawn_arecord(config: &AudioConfig) -> Result<Child, AppError> {
    let child = Command::new("arecord")
        .args([
            "--quiet",
            "-t",
            "raw",
            "-D",
            &config.pcm,
            "-f",
            &format!("S{}_LE", config.bits_per_sample),
            "-r",
            &config.sample_rate.to_string(),
            "-c",
            &config.channels.to_string(),
            "--buffer-size",
            &config.buffer_size.to_string(),
            "--period-size",
            &config.period_size.to_string(),
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()?;
    Ok(child)
}
