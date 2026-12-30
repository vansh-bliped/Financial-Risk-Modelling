import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.interpolate import CubicHermiteSpline, PchipInterpolator
from pathlib import Path

# In Colab, upload both prepared CSV files.
try:
    from google.colab import files
except ImportError:
    files = None
if files is not None:
    files.upload()
h = pd.read_csv('HW_Historical_MIBOR.csv', parse_dates=['Date']).sort_values('Date')
o = pd.read_csv('HW_OIS_Curve.csv', parse_dates=['Date']).sort_values('Years')
assert o.Date.nunique() == 1 and h.Date.iloc[-1] == o.Date.iloc[0]
r = h.MIBOR_decimal.to_numpy()
phi, c = np.polyfit(r[:-1], r[1:], 1)
assert 0 < phi < 1
N, dt, seed = 10000, 1/252, 42
a = -np.log(phi)/dt
b = c/(1-phi)
sigma = np.std(r[1:] - c - phi*r[:-1], ddof=2)*np.sqrt(2*a/(1-phi**2))
r0 = r[-1]
print(f'a={a:.8f}, b={b:.6%}, sigma={sigma:.6%}, r0={r0:.6%}')

# Simplified OIS bootstrap: annual fixed payments, single payment for <=1Y,
# year fractions as supplied, single discount curve, no settlement lag.
T = np.r_[0., o.Years.to_numpy()]
P = [1.]
for t, s in zip(T[1:], o.OIS_decimal):
    if t <= 1:
        p = 1/(1+s*t)
    else:
        prior = sum(P[np.where(np.isclose(T[:len(P)], k))[0][0]] for k in range(1, int(t)))
        p = (1-s*prior)/(1+s)
    P.append(p)
P = np.array(P)
assert np.all(P>0)
# Interpolate integrated forward rate -log(P), pin initial forward to overnight rate.
L = -np.log(P)
slopes = PchipInterpolator(T,L).derivative()(T)
slopes[0] = r0
curve = CubicHermiteSpline(T,L,slopes)
def forward(t):
    t = np.asarray(t)
    return curve.derivative()(np.minimum(t,T[-1]))
def discount(t):
    t = np.asarray(t)
    return np.exp(-curve(np.minimum(t,T[-1]))-slopes[-1]*np.maximum(t-T[-1],0))
# Reprice input swaps under the simplified conventions.
repriced = []
for t in T[1:]:
    annuity = t*discount(t) if t<=1 else sum(discount(k) for k in range(1,int(t)+1))
    repriced.append((1-discount(t))/annuity)
assert np.allclose(repriced,o.OIS_decimal)
o['Discount_factor'] = P[1:]
o['Zero_rate_pct'] = L[1:]/T[1:]*100
o['Repriced_OIS_pct'] = np.array(repriced)*100
print(o.to_string(index=False))

# Exact Gaussian transitions: HW r=x+alpha(t), dx=-a*x*dt+sigma*dW.
time = np.arange(round(5.5/dt)+1)*dt
alpha = forward(time)+sigma**2/(2*a**2)*(1-np.exp(-a*time))**2
# theta is piecewise defined; at spline knots use the right derivative.
fprime = np.where(time<T[-1],curve.derivative(2)(np.minimum(time,T[-1])),0.)
theta = fprime+a*forward(time)+sigma**2/(2*a)*(1-np.exp(-2*a*time))
rng = np.random.default_rng(seed)
V = np.empty((len(time),N)); H = np.empty_like(V)
V[0] = r0; H[0] = r0
x = np.zeros(N)
decay = np.exp(-a*dt)
shock = sigma*np.sqrt(-np.expm1(-2*a*dt)/(2*a))
for i in range(1,len(time)):
    z = rng.standard_normal(N)
    V[i] = b+(V[i-1]-b)*decay+shock*z
    x = decay*x+shock*z
    H[i] = x+alpha[i]
means = {'Vasicek': b+(r0-b)*np.exp(-a*time), 'Hull-White':alpha}
rows=[]
for name, paths in [('Vasicek',V),('Hull-White',H)]:
    for t in [3.5,4.5,5.5]:
        i=round(t/dt); q=paths[i]*100
        rows.append([name,t,means[name][i]*100,q.mean(),np.median(q),q.std(ddof=1),*np.percentile(q,[2.5,97.5])])
results=pd.DataFrame(rows,columns=['Model','Years','Analytical_pct','MC_mean_pct','Median_pct','SD_pct_points','P2.5_pct','P97.5_pct'])
print(results.round(4).to_string(index=False))
results.to_csv('Model_Comparison.csv',index=False)
o.to_csv('Bootstrapped_OIS.csv',index=False)
pd.DataFrame({'Years':time,'Forward_pct':forward(time)*100,'Theta':theta,'HW_expected_pct':alpha*100,'Vasicek_expected_pct':means['Vasicek']*100}).to_csv('Model_Curve.csv',index=False)
for name, paths in [('Vasicek',V),('Hull-White',H)]:
    plt.figure(figsize=(11,5)); plt.plot(time,paths[:,:50]*100,alpha=.15); plt.plot(time,means[name]*100,label='Analytical mean'); plt.xlabel('Years'); plt.ylabel('Rate (%)'); plt.title(name+' simulated paths'); plt.legend(); plt.tight_layout(); plt.savefig(name+'_paths.png',dpi=180); plt.show()
plt.figure(figsize=(11,5))
for name, paths in [('Vasicek',V),('Hull-White',H)]:
    lo,hi=np.percentile(paths,[2.5,97.5],axis=1)*100
    line,=plt.plot(time,means[name]*100,label=name); plt.fill_between(time,lo,hi,alpha=.12,color=line.get_color())
plt.xlabel('Years'); plt.ylabel('Rate (%)'); plt.title('Expected short rates and 95% prediction intervals'); plt.legend(); plt.tight_layout(); plt.savefig('Model_Comparison.png',dpi=180); plt.show()
if files is not None:
    import zipfile
    with zipfile.ZipFile('Hull_White_Results.zip','w') as z:
        for f in ['Model_Comparison.csv','Bootstrapped_OIS.csv','Model_Curve.csv','Vasicek_paths.png','Hull-White_paths.png','Model_Comparison.png']:
            z.write(f)
    files.download('Hull_White_Results.zip')
