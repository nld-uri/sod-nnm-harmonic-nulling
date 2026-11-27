"""SOD-NNM: SSM-fit baseline trained on increasing energy ranges (noise-free, order 7, 8 rad/s low-pass).
   Shows why the baseline is restricted to H <= 0.5: the polynomial normal form fails when trained higher."""
import numpy as np
from t28_baselines import X0, lp8, ssm_nf_fit, binned
b=np.array([1e-4,1e-2,0.5,10,80])
for Em in [0.5,10,100]:
    print(f"trained on H <= {Em:5g}: median error in bins [1e-4,1e-2],[1e-2,0.5],[0.5,10],[10,80] =",
          "  ".join(f"{x:.1e}" for x in binned(*ssm_nf_fit(lp8(X0),order=7,Emax=Em),b)))
