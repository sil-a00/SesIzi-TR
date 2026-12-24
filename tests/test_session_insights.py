import io
import wave
import numpy as np
import pytest
from src.session_insights import (signal_profile, wav_bytes, match_frequency,
                                  highlighted_transcript, waveform_envelope)


def test_silent_and_quiet_recordings():
    silent = signal_profile(np.zeros(16000), 16000)
    assert silent['duration'] == 1
    assert silent['warnings']
    quiet = signal_profile(np.full(16000, .001), 16000)
    assert quiet['rms_dbfs'] == pytest.approx(-60)
    assert 'düşük' in quiet['warnings'][0]


def test_peak_and_near_full_scale():
    profile = signal_profile(np.array([0., -1., .5, .99]), 4)
    assert profile['peak_dbfs'] == 0
    assert profile['near_full_percent'] == 50
    assert profile['warnings']


@pytest.mark.parametrize('audio', [[], [float('nan')], [[.1]]])
def test_invalid_signal(audio):
    with pytest.raises(ValueError):
        signal_profile(audio, 16000)


def test_wav_is_mono_pcm_with_correct_samples():
    encoded = wav_bytes([-2, -.5, 0, .5, 2], 16000)
    with wave.open(io.BytesIO(encoded), 'rb') as f:
        assert (f.getnchannels(), f.getsampwidth(), f.getframerate(), f.getnframes()) == (1, 2, 16000, 5)
        assert np.frombuffer(f.readframes(5), dtype='<i2').tolist() == [-32768, -16384, 0, 16384, 32767]


def test_counts_keep_types_separate():
    assert match_frequency([{'keyword': 'ses'}]*2, [{'keyword': 'ses'}]) == [
        {'Kelime': 'ses', 'Tür': 'Tam', 'Adet': 2},
        {'Kelime': 'ses', 'Tür': 'Yaklaşık', 'Adet': 1}]


def test_transcript_escapes_and_filters_alternative():
    words = [{'word': '<script>', 'start': 0, 'end': 1}, {'word': 'ses', 'start': 1, 'end': 2}]
    exact = [{'start': 0, 'end': 1, 'source': 'processed'}]
    fuzzy = [{'start': 1, 'end': 2, 'source': 'original'}]
    output = highlighted_transcript(words, exact, fuzzy, 'original')
    assert '&lt;script&gt;' in output and '<script>' not in output
    assert 'si-mark-exact' not in output
    assert '<mark class="si-mark-fuzzy">ses</mark>' in output


def test_envelope_preserves_extremes_and_bounds_rows():
    signal = np.zeros(16001)
    signal[234] = .9
    signal[7000] = -.8
    rows = waveform_envelope(signal, 16000, 1000)
    assert len(rows) <= 1000
    assert max(r['Üst'] for r in rows) == .9
    assert min(r['Alt'] for r in rows) == -.8
