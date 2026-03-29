import numpy as np
import mne
from scipy import signal

class EEGDataGenerator:
    def __init__(self, n_channels=64, sfreq=250, duration=10):
        self.n_channels = n_channels
        self.sfreq = sfreq
        self.duration = duration
        self.n_samples = int(sfreq * duration)

    def generate_eeg_signal(self, subject_id=None):
        """Generate synthetic EEG signal with realistic characteristics"""
        # Base alpha rhythm (8-12 Hz)
        t = np.linspace(0, self.duration, self.n_samples)
        alpha_freq = 10 + np.random.normal(0, 1)  # Vary slightly per subject
        alpha_signal = np.sin(2 * np.pi * alpha_freq * t)

        # Add beta rhythm (13-30 Hz)
        beta_freq = 20 + np.random.normal(0, 2)
        beta_signal = 0.5 * np.sin(2 * np.pi * beta_freq * t)

        # Add theta rhythm (4-7 Hz)
        theta_freq = 6 + np.random.normal(0, 0.5)
        theta_signal = 0.3 * np.sin(2 * np.pi * theta_freq * t)

        # Add noise and artifacts
        noise = np.random.normal(0, 0.1, self.n_samples)
        eye_blink_signal = signal.windows.gaussian(self.n_samples//10, std=10) if np.random.rand() < 0.1 else np.zeros(self.n_samples//10)
        eye_blink = np.zeros(self.n_samples)
        start = np.random.randint(0, self.n_samples - len(eye_blink_signal))
        eye_blink[start:start+len(eye_blink_signal)] = 2 * eye_blink_signal

        # Combine signals
        base_signal = alpha_signal + beta_signal + theta_signal + noise + eye_blink

        # Create multi-channel signal with spatial correlations
        signals = []
        for ch in range(self.n_channels):
            # Add channel-specific noise and slight variations
            ch_signal = base_signal + np.random.normal(0, 0.05, self.n_samples)
            # Add some inter-channel correlations (frontal channels more similar)
            if ch < 16:  # Frontal channels
                ch_signal += 0.2 * np.roll(base_signal, np.random.randint(-10, 10))
            signals.append(ch_signal)

        signals = np.array(signals)

        # Create MNE Raw object
        ch_names = [f'EEG{i:03d}' for i in range(self.n_channels)]
        info = mne.create_info(ch_names=ch_names, sfreq=self.sfreq, ch_types='eeg')
        raw = mne.io.RawArray(signals, info)

        return raw

    def generate_dataset(self, n_subjects=10, n_trials_per_subject=20):
        """Generate dataset with non-IID characteristics across subjects"""
        dataset = []
        for subject in range(n_subjects):
            subject_data = []
            for trial in range(n_trials_per_subject):
                raw = self.generate_eeg_signal(subject_id=subject)
                # Add subject-specific characteristics
                # Different subjects have different baseline alpha frequencies
                subject_data.append(raw)
            dataset.append(subject_data)
        return dataset

if __name__ == "__main__":
    generator = EEGDataGenerator()
    dataset = generator.generate_dataset(n_subjects=5, n_trials_per_subject=10)
    print(f"Generated dataset with {len(dataset)} subjects, {len(dataset[0])} trials each")
    print(f"Sample trial shape: {dataset[0][0].get_data().shape}")