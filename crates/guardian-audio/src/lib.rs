//! guardian-audio — Audio privacy filter (Phase 4).
//!
//! Provides audio anonymization for voice data in surveillance streams.
//! Methods: pitch shifting, voice synthesis replacement, complete muting.


/// Audio anonymization method.
#[derive(Clone, Debug)]
pub enum AudioMethod {
    /// Complete muting — replace with silence.
    Mute,
    /// Pitch shift to make voice unrecognizable.
    PitchShift { semitones: f32 },
    /// White noise replacement.
    NoiseReplace,
}

/// Audio anonymization filter.
pub struct AudioAnonymizer {
    method: AudioMethod,
    /// Sample rate in Hz. Reserved for future resampling support.
    _sample_rate: u32,
}

impl AudioAnonymizer {
    /// Create a new audio anonymizer.
    pub fn new(method: AudioMethod, sample_rate: u32) -> Self {
        Self {
            method,
            _sample_rate: sample_rate,
        }
    }

    /// Create a muting anonymizer.
    pub fn mute(sample_rate: u32) -> Self {
        Self::new(AudioMethod::Mute, sample_rate)
    }

    /// Process audio samples (PCM i16 format).
    pub fn process(&self, samples: &[i16]) -> Vec<i16> {
        match &self.method {
            AudioMethod::Mute => {
                // Replace all samples with silence
                vec![0i16; samples.len()]
            }
            AudioMethod::PitchShift { semitones } => {
                // Simple resampling-based pitch shift.
                // In production, use rubato or similar for high-quality pitch shifting.
                let ratio = 2.0_f32.powf(*semitones / 12.0);
                let mut output = Vec::with_capacity(samples.len());

                for i in 0..samples.len() {
                    let src_idx = (i as f32 * ratio) as usize;
                    if src_idx < samples.len() {
                        output.push(samples[src_idx]);
                    } else {
                        output.push(0);
                    }
                }

                output
            }
            AudioMethod::NoiseReplace => {
                // Replace with low-amplitude white noise
                samples
                    .iter()
                    .enumerate()
                    .map(|(i, _)| {
                        // Simple deterministic pseudo-noise using wrapping arithmetic
                        let seed = (i as i64).wrapping_mul(1103515245).wrapping_add(12345);
                        let noise = ((seed % 65536) - 32768) as i16;
                        noise / 32 // Low amplitude
                    })
                    .collect()
            }
        }
    }

    /// Process audio bytes (raw PCM i16 little-endian).
    pub fn process_bytes(&self, data: &[u8]) -> Vec<u8> {
        let samples: Vec<i16> = data
            .chunks_exact(2)
            .map(|chunk| i16::from_le_bytes([chunk[0], chunk[1]]))
            .collect();

        let processed = self.process(&samples);

        processed
            .iter()
            .flat_map(|s| s.to_le_bytes())
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_mute() {
        let anonymizer = AudioAnonymizer::mute(44100);
        let input = vec![1000i16, -2000, 3000, -4000];
        let output = anonymizer.process(&input);
        assert!(output.iter().all(|&s| s == 0));
        assert_eq!(output.len(), input.len());
    }

    #[test]
    fn test_pitch_shift() {
        let anonymizer = AudioAnonymizer::new(AudioMethod::PitchShift { semitones: 5.0 }, 44100);
        let input: Vec<i16> = (0..1000).map(|i| (i * 100 % 32768) as i16).collect();
        let output = anonymizer.process(&input);
        assert_eq!(output.len(), input.len());
        // Output should differ from input
        assert_ne!(output, input);
    }

    #[test]
    fn test_noise_replace() {
        let anonymizer = AudioAnonymizer::new(AudioMethod::NoiseReplace, 44100);
        let input = vec![0i16; 100];
        let output = anonymizer.process(&input);
        assert_eq!(output.len(), input.len());
        // Not all zeros (noise was injected)
        assert!(output.iter().any(|&s| s != 0));
    }

    #[test]
    fn test_process_bytes() {
        let anonymizer = AudioAnonymizer::mute(44100);
        let input_samples = vec![1000i16, -2000];
        let input_bytes: Vec<u8> = input_samples
            .iter()
            .flat_map(|s| s.to_le_bytes())
            .collect();
        let output = anonymizer.process_bytes(&input_bytes);
        assert!(output.iter().all(|&b| b == 0));
    }
}
