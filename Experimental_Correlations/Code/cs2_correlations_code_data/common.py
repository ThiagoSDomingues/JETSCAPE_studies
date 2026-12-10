import numpy as np
from scipy.special import erfc, erfcx
def fknee(n, nk, s):
    z = (n - nk) / s
    # sqrt(2/pi) exp(-z^2/2)/erfc(z/sqrt2) written stably with erfcx
    return n - s * np.sqrt(2 / np.pi) / erfcx(z / np.sqrt(2))
def model(c, n, nk, s):
    return (n / fknee(n, nk, s)) ** c
ALICE_KNEE = {"I": (1.1370, 0.0348), "II": (1.1040, 0.0202), "III": (1.1200, 0.0359),
              "V": (1.1450, 0.0268), "VI": (1.1090, 0.0185), "VII": (1.1120, 0.0183),
              "VIII": (1.1248, 0.0227), "IX": (1.1144, 0.0186)}
