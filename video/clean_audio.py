"""Moderate noise reduction and level matching of the voice tracks -> raw/<name>.f32

Decision-directed Wiener filter. The noise spectrum comes from a pause in the
same recording; the gain never drops below FLOOR, so the voice stays natural.
"""
import json
import subprocess
from pathlib import Path

import numpy as np
from scipy.signal import istft, stft

RAW, SR = Path(__file__).parent / "raw", 48000
PAUSES = {"Dahayu": [(0.0, 0.4), (10.25, 10.65), (24.78, 25.2)], "Miftah": [(1.0, 2.1), (16.0, 18.4), (31.5, 32.9)],
          "Nashwa": [(0.3, 2.1), (16.4, 17.5)], "Davin": [(13.9, 15.0), (26.0, 27.3), (36.6, 37.9)]}
FLOOR = {"Dahayu": -9, "Miftah": -13, "Nashwa": -6, "Davin": -10}


def ff(args, data=None):
    return subprocess.run(["ffmpeg", "-hide_banner", "-nostats", *args], input=data, capture_output=True)


for n, ps in PAUSES.items():
    x = np.frombuffer(ff(["-v", "error", "-i", str(RAW / f"{n}.mp4"), "-vn", "-ac", "1", "-ar", str(SR), "-af", "highpass=f=90",
                          "-f", "f32le", "-"]).stdout, np.float32)
    f, t, Z = stft(x, SR, nperseg=1536, noverlap=1152)
    P = np.abs(Z) ** 2
    m = np.zeros(len(t), bool)
    for a, b in ps:
        m |= (t > a + 0.03) & (t < b - 0.03)
    N = np.maximum(P[:, m].mean(1), 1e-14)
    N = np.exp(np.convolve(np.pad(np.log(N), 2, "edge"), np.ones(5) / 5, "valid"))
    g0, G, prev = 10 ** (FLOOR[n] / 20), np.empty_like(P), np.zeros(len(f))
    for k in range(P.shape[1]):
        post = P[:, k] / N
        xi = 0.96 * prev + 0.04 * np.maximum(post - 1, 0)
        g = np.maximum(xi / (1 + xi), g0)
        prev = g * g * post
        G[:, k] = g
    y = istft(Z * G, SR, nperseg=1536, noverlap=1152)[1][:len(x)].astype(np.float32)
    raw = ["-f", "f32le", "-ar", str(SR), "-ac", "1", "-i", "-"]
    comp = "acompressor=threshold=-24dB:ratio=2:attack=10:release=180"
    s = ff([*raw, "-af", comp + ",loudnorm=I=-16:TP=-2:LRA=8:print_format=json", "-f", "null", "-"], y.tobytes()).stderr.decode()
    d = json.loads(s[s.rindex("{"):s.rindex("}") + 1])
    gain = -16 - float(d["input_i"])
    z = ff(["-v", "error", *raw, "-af", f"{comp},volume={gain:.2f}dB,alimiter=limit=0.8:attack=4:release=60:level=0", "-f", "f32le", "-"], y.tobytes()).stdout
    (RAW / f"{n}.f32").write_bytes(z)
    z = np.frombuffer(z, np.float32)
    lv = lambda v: 20 * np.log10(np.sqrt((v ** 2).mean()) + 1e-7)  # noqa: E731
    a, b = ps[1] if n != "Miftah" else ps[0]
    e = [lv(v) for v in z[:len(z) // 960 * 960].reshape(-1, 960)]
    print(f"{n}: gain {gain:.1f} dB, pause {lv(z[int((a + .1) * SR):int((b - .1) * SR)]):.0f} dB, speech {np.percentile(e, 90):.0f} dB, peak {abs(z).max():.2f}, len {len(z) / SR:.2f}")
