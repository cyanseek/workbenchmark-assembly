"""Public workcell dimensions and joint servo calibration. SI units."""

DT = 0.0005
PITCH = 0.016
TOP = 0.04
H = 0.0192
STUD = 0.004
OPEN = 0.0153
CLOSE = 0.01146
HOME = (-0.175, 0.388, 0.224, 0.0)
WIDTH, HEIGHT = 1728, 896
GAINS = ((40000.0, 608.0), (35000.0, 350.0), (38000.0, 240.0), (18.0, 0.108), (2800.0, 11.0))
BIAS = 9.81 * (0.23 + 0.12 + 4 * 0.012) / GAINS[2][0]
