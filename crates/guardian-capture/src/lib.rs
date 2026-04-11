//! guardian-capture — Input source management.
//!
//! Provides CaptureSource implementations: FileCapture, DirectoryCapture.
//! V4L2 and RTSP sources are stubs awaiting hardware-specific dependencies.

use anyhow::Result;
use async_trait::async_trait;
use guardian_core::contracts::*;
use std::path::{Path, PathBuf};
use tracing::{debug, info};

/// Captures a single image file and returns it once.
pub struct FileCapture {
    path: PathBuf,
    sent: bool,
}

impl FileCapture {
    /// Create a file capture source for a single image.
    pub fn new(path: impl AsRef<Path>) -> Self {
        Self {
            path: path.as_ref().to_path_buf(),
            sent: false,
        }
    }
}

#[async_trait]
impl CaptureSource for FileCapture {
    async fn next_frame(&mut self) -> Result<Option<SecureBytes>> {
        if self.sent {
            return Ok(None);
        }
        self.sent = true;
        let data = tokio::fs::read(&self.path).await?;
        info!(path = %self.path.display(), bytes = data.len(), "captured file");
        Ok(Some(SecureBytes::from_raw(data)))
    }

    fn name(&self) -> &str {
        "file-capture"
    }

    async fn stop(&mut self) -> Result<()> {
        Ok(())
    }
}

/// Captures all image files in a directory sequentially.
pub struct DirectoryCapture {
    files: Vec<PathBuf>,
    index: usize,
}

impl DirectoryCapture {
    /// Scan a directory for image files (jpg, jpeg, png, bmp, webp).
    pub fn new(dir: impl AsRef<Path>) -> Result<Self> {
        let mut files: Vec<PathBuf> = std::fs::read_dir(dir.as_ref())?
            .filter_map(|entry| {
                let entry = entry.ok()?;
                let path = entry.path();
                let ext = path.extension()?.to_str()?.to_lowercase();
                if matches!(ext.as_str(), "jpg" | "jpeg" | "png" | "bmp" | "webp") {
                    Some(path)
                } else {
                    None
                }
            })
            .collect();
        files.sort();
        info!(count = files.len(), "directory capture initialized");
        Ok(Self { files, index: 0 })
    }
}

#[async_trait]
impl CaptureSource for DirectoryCapture {
    async fn next_frame(&mut self) -> Result<Option<SecureBytes>> {
        if self.index >= self.files.len() {
            return Ok(None);
        }
        let path = &self.files[self.index];
        self.index += 1;
        let data = tokio::fs::read(path).await?;
        debug!(path = %path.display(), index = self.index, "captured frame");
        Ok(Some(SecureBytes::from_raw(data)))
    }

    fn name(&self) -> &str {
        "directory-capture"
    }

    async fn stop(&mut self) -> Result<()> {
        self.index = self.files.len();
        Ok(())
    }
}

/// V4L2 camera capture (Linux only).
/// Requires v4l crate — placeholder for Phase 2+.
pub struct V4l2Capture {
    device_path: String,
    _width: u32,
    _height: u32,
    stopped: bool,
}

impl V4l2Capture {
    /// Create a V4L2 capture source.
    pub fn new(device_path: &str, width: u32, height: u32) -> Self {
        Self {
            device_path: device_path.to_string(),
            _width: width,
            _height: height,
            stopped: false,
        }
    }
}

#[async_trait]
impl CaptureSource for V4l2Capture {
    async fn next_frame(&mut self) -> Result<Option<SecureBytes>> {
        if self.stopped {
            return Ok(None);
        }
        // V4L2 requires platform-specific implementation.
        // In production: open /dev/videoX via v4l crate, grab MJPEG/YUYV frame,
        // convert to RGB, wrap in SecureBytes.
        anyhow::bail!(
            "V4L2 capture not available on this platform (device: {})",
            self.device_path
        )
    }

    fn name(&self) -> &str {
        "v4l2-capture"
    }

    async fn stop(&mut self) -> Result<()> {
        self.stopped = true;
        Ok(())
    }
}

/// RTSP stream capture.
/// Requires retina crate — placeholder for Phase 2+.
pub struct RtspCapture {
    url: String,
    stopped: bool,
}

impl RtspCapture {
    /// Create an RTSP capture source.
    pub fn new(url: &str) -> Self {
        Self {
            url: url.to_string(),
            stopped: false,
        }
    }
}

#[async_trait]
impl CaptureSource for RtspCapture {
    async fn next_frame(&mut self) -> Result<Option<SecureBytes>> {
        if self.stopped {
            return Ok(None);
        }
        // RTSP requires retina or ffmpeg-next crate.
        // In production: connect to RTSP server, decode H.264/H.265 frames,
        // convert to RGB, wrap in SecureBytes.
        anyhow::bail!("RTSP capture requires retina crate (url: {})", self.url)
    }

    fn name(&self) -> &str {
        "rtsp-capture"
    }

    async fn stop(&mut self) -> Result<()> {
        self.stopped = true;
        Ok(())
    }
}

/// Factory function to create capture source from config.
pub fn create_capture(config: &CaptureConfig) -> Result<Box<dyn CaptureSource>> {
    match config.source {
        CaptureSourceType::File => {
            let path = Path::new(&config.path);
            if path.is_dir() {
                Ok(Box::new(DirectoryCapture::new(path)?))
            } else {
                Ok(Box::new(FileCapture::new(path)))
            }
        }
        CaptureSourceType::V4l2 => {
            let width = config.width.unwrap_or(640);
            let height = config.height.unwrap_or(480);
            Ok(Box::new(V4l2Capture::new(&config.path, width, height)))
        }
        CaptureSourceType::Rtsp => Ok(Box::new(RtspCapture::new(&config.path))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use tempfile::NamedTempFile;

    fn create_test_image() -> NamedTempFile {
        let mut file = NamedTempFile::with_suffix(".png").unwrap();
        // Create a minimal 1x1 PNG
        let img = image::ImageBuffer::from_pixel(4, 4, image::Rgb([128u8, 128, 128]));
        let mut buf = std::io::Cursor::new(Vec::new());
        img.write_to(&mut buf, image::ImageFormat::Png).unwrap();
        file.write_all(&buf.into_inner()).unwrap();
        file
    }

    #[tokio::test]
    async fn test_file_capture_returns_once() {
        let tmp = create_test_image();
        let mut capture = FileCapture::new(tmp.path());

        let frame1 = capture.next_frame().await.unwrap();
        assert!(frame1.is_some());

        let frame2 = capture.next_frame().await.unwrap();
        assert!(frame2.is_none());
    }

    #[tokio::test]
    async fn test_file_capture_data_not_empty() {
        let tmp = create_test_image();
        let mut capture = FileCapture::new(tmp.path());

        let frame = capture.next_frame().await.unwrap().unwrap();
        assert!(!frame.is_empty());
    }
}
