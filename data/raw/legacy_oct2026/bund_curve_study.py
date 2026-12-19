"""Recover discount curve from REAL German federal bond prices, 09 Oct 2026.
Data: Deutsche Bundesbank monthly October 2026 PDF, page 8 (as-of 09.10.2026).
https://www.bundesbank.de/resource/blob/972754/cde2e03af45abd71f2fdff8805740929/472B63F073F071307366337C94F8C870/2026-10-data.pdf

No fabricated prices. Coupon dates are reconstructed from maturity dates using an
annual-payment assumption, ACT/ACT on accrual and ACT/365F for curve times. The
published DIRTY prices are treated as settlement on 2026-10-13 (T+2), validated
against stated clean prices plus approximate accrued interest. Issues whose
coupon schedules cannot be trusted are removed via an accrued-interest check.
The resulting curve is an estimate from German federal bonds, *not* ECB's
cross-sovereign AAA euro-area Svensson curve.
"""
from pathlib import Path
from datetime import date
import pandas as pd
import numpy as np
from dateutil.relativedelta import relativedelta
from scipy.optimize import minimize, least_squares
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE=Path(__file__).resolve().parent
INPUT=HERE/'bund_prices_2026-10-09.csv'
SETTLEMENT=date(2026,10,13)
SEED=20261011
T_MAX=10.5
GRID=np.arange(0.5,T_MAX+0.00001,0.5)
N=len(GRID)
R=np.diff(np.eye(N),2,axis=0)
L=R.T@R
LAMBDAS=np.r_[0, np.logspace(-4,9,90)]


def previous_next_coupon(maturity, settlement):
    curr=maturity
    while curr > settlement:
        curr-=relativedelta(years=1)
    return curr,curr+relativedelta(years=1)


def future_cashflows(maturity,coupon_percent,settlement):
    dates=[maturity]
    while dates[-1]-relativedelta(years=1)>settlement:
        dates.append(dates[-1]-relativedelta(years=1))
    dates.sort()
    ts=np.array([(d-settlement).days/365.0 for d in dates],float)
    amounts=np.repeat(float(coupon_percent),len(ts))
    if not len(ts):raise ValueError('bond already expired')
    amounts[-1]+=100.0
    if np.max(ts)>T_MAX:raise ValueError('outside curve range')
    return ts,amounts


def factor_loadings(t):
    """D(t) = affine interpolation of D(0)=1 and half-year discount knots.
    Returns constant and N-vector for any 0<t<=T_MAX.
    """
    if not 0<=t<=GRID[-1]:raise ValueError(f'outside grid {t}')
    if t==0: return 1.0,np.zeros(N)
    idx=np.searchsorted(GRID,t)
    weights=np.zeros(N)
    if idx==0:
        f=t/GRID[0]; weights[0]=f
        return 1-f, weights
    if idx==len(GRID):
        weights[-1]=1
        return 0.0,weights
    lo=idx-1; hi=idx
    r=(t-GRID[lo])/(GRID[hi]-GRID[lo])
    weights[lo]=1-r;weights[hi]=r
    return 0.0,weights


def make_dataset():
    raw=pd.read_csv(INPUT)
    rows=[]
    for _,r in raw.iterrows():
        maturity=date.fromisoformat(r.maturity)
        years=(maturity-SETTLEMENT).days/365.0
        if years<=0.12 or years>T_MAX or 'GREEN' in r.security_type:
            continue
        before,after=previous_next_coupon(maturity,SETTLEMENT)
        accrued_expected=float(r.coupon_pct)*(SETTLEMENT-before).days/(after-before).days
        accrued_obs=float(r.dirty_price-r.clean_price)
        accrued_deviation=abs(accrued_expected-accrued_obs)
        # mismatched accrual identifies short first/last stubs or special coupon schedules.
        if accrued_deviation>0.09:
            print(f'Excluded mismatched coupon schedule: {r["isin"]}, obs {accrued_obs:.3f}, exp {accrued_expected:.3f}')
            continue
        ts,amts=future_cashflows(maturity,r.coupon_pct,SETTLEMENT)
        b=0.0; a=np.zeros(N)
        for t,amt in zip(ts,amts):
            c,v=factor_loadings(t)
            b+=amt*c
            a+=amt*v
        rows.append(dict(isin=r['isin'],coupon_pct=r.coupon_pct,
                         maturity=r.maturity,years=years,
                         clean_price=r.clean_price,dirty_price=r.dirty_price,
                         yield_pct=r.yield_pct,accrued_expected=accrued_expected,
                         accrued_observed=accrued_obs,
                         coupon_dates=len(ts), b=b,a=a))
    df=pd.DataFrame(rows)
    A=np.vstack(df.a.to_numpy())
    b=np.array(df.b,float)
    y=np.array(df.dirty_price,float)
    df.drop(columns=['a','b']).to_csv(HERE/'bund_curve_selected_2026-10-09.csv',index=False,float_format='%.8f')
    return df,A,b,y


def solve_curve(A,b,y,lam):
    """Solve Tikhonov using SVD-like stable least-squares augmentation."""
    Z=np.vstack((A,np.sqrt(lam)*R)) if lam>0 else A
    v=np.r_[y-b,np.zeros(R.shape[0])] if lam>0 else y-b
    return np.linalg.lstsq(Z,v,rcond=1e-12)[0]


def loocv_lambda(A,b,y):
    target=y-b
    G=A.T@A
    h=A.T@target
    best=(np.inf,None)
    # LOOCV via leverage scores; λ=0 allowed if full column rank.
    for lam in LAMBDAS:
        H=G+lam*L
        if np.linalg.cond(H)>1e13:continue
        try:
            S_cols=np.linalg.solve(H,A.T)
            d=np.linalg.solve(H,h)
        except np.linalg.LinAlgError:
            continue
        lev=np.einsum('ij,ji->i',A,S_cols)
        denom=1-lev
        if np.min(denom)<1e-5:continue
        residual=(y-b-A@d)/denom
        loocv=np.sqrt(np.mean(residual**2))
        if loocv<best[0]:best=(loocv,float(lam))
    if best[1] is None:raise RuntimeError('No CV lambda')
    return best[1],best[0]


def solve_shape(A,b,y,lam,x0):
    """Monotonicity D(0)=1 >= D(0.5) ... >= D(10.5) >=0.5."""
    G=A.T@A + lam*L
    h=A.T@(y-b)
    # constraint first knot <=1, consecutive knots non-increasing
    from scipy.optimize import LinearConstraint, Bounds
    E=np.zeros((N,N)); E[0,0]=-1
    for j in range(1,N):E[j,j-1]=1;E[j,j]=-1
    cons=LinearConstraint(E,np.r_[-1,np.zeros(N-1)],np.full(N,np.inf))
    d0=np.minimum.accumulate(np.clip(x0,0.50,1.0))
    out=minimize(lambda d: .5*d@G@d-h@d, d0,
                 jac=lambda d:G@d-h,method='SLSQP',
                 constraints=[cons],bounds=Bounds(.5*np.ones(N),np.ones(N)),
                 options={'ftol':1e-9,'maxiter':1000})
    if not out.success and np.max(np.diff(out.x))>1e-5:
        raise RuntimeError(out.message)
    return out.x


def ns_predictions(train, evaluate, df, observed):
    """Nelson-Siegel 3-parameter pricing baseline with fixed decay tau=2 years.
    This is a parametric comparator, not an ECB or Bundesbank official curve.
    """
    streams=[]
    for _,row in df.iterrows():
        t,c=future_cashflows(date.fromisoformat(row.maturity),row.coupon_pct,SETTLEMENT)
        streams.append((t,c))
    def predicted(indices,beta):
        out=[]
        for i in indices:
            t,c=streams[i]
            tau=2.0
            x=t/tau
            B=(1-np.exp(-x))/x
            r=beta[0]+beta[1]*B+beta[2]*(B-np.exp(-x))
            out.append(np.dot(c,np.exp(-t*r)))
        return np.array(out)
    opt=least_squares(lambda z:predicted(train,z)-observed[train],
        x0=np.array([.035,-.01,.01]), bounds=([.0,-.15,-.15],[.15,.15,.15]),
        xtol=1e-12, ftol=1e-12,gtol=1e-12,max_nfev=2000)
    return predicted(evaluate,opt.x)


def kfold_oof(A,b,y,df):
    rng=np.random.default_rng(SEED)
    order=rng.permutation(len(y))
    folds=np.array_split(order,5)
    rows=[]
    for fold,k in enumerate(folds):
        train=np.setdiff1d(np.arange(len(y)),k)
        lam,inner_cv=loocv_lambda(A[train],b[train],y[train])
        methods={'МНК':solve_curve(A[train],b[train],y[train],0),
                 'Тихонов + LOOCV':solve_curve(A[train],b[train],y[train],lam)}
        methods['Тихонов + ограничения']=solve_shape(A[train],b[train],y[train],lam,methods['Тихонов + LOOCV'])
        pns=ns_predictions(train,k,df,y)
        for i,e in zip(k,y[k]-pns):
            rows.append(dict(isin=str(df.iloc[i]['isin']),fold=fold,method='Нельсон–Сигель (tau=2)',
                          error_price=e,absolute_error=abs(e),squared_error=e**2,
                          lambda_selected=np.nan))
        for method,d in methods.items():
            errs=y[k]-(b[k]+A[k]@d)
            for i,e in zip(k,errs):rows.append(dict(isin=str(df.iloc[i]['isin']),fold=fold,method=method,
                                     error_price=e,absolute_error=abs(e),
                                     squared_error=e**2,lambda_selected=lam))
    out=pd.DataFrame(rows)
    out.to_csv(HERE/'bund_curve_cv_predictions.csv',index=False)
    agg=out.groupby('method').agg(n=('squared_error','count'),
                 MAE=('absolute_error','mean'),MSE=('squared_error','mean'))
    agg['RMSE']=np.sqrt(agg.MSE)
    agg=agg.drop(columns='MSE')
    agg.to_csv(HERE/'bund_curve_cv_summary.csv')
    return agg,out


def run():
    df,A,b,y=make_dataset()
    lam,cv=loocv_lambda(A,b,y)
    ols=solve_curve(A,b,y,0)
    d=solve_curve(A,b,y,lam)
    d_shape=solve_shape(A,b,y,lam,d)
    pred_ols=b+A@ols
    pred_tik=b+A@d
    pred_shape=b+A@d_shape
    stats=kfold_oof(A,b,y,df)
    stats_oof,_=stats
    ycurve=-np.log(d)/GRID *100
    yshape=-np.log(d_shape)/GRID*100
    curve=pd.DataFrame({'maturity_years':GRID,'discount_ols':ols,'discount_tikhonov':d,
                        'discount_shape':d_shape,'yield_ols_pct':-np.log(np.maximum(ols,1e-5))/GRID*100,
                        'yield_tikhonov_pct':ycurve,'yield_shape_pct':yshape})
    curve.to_csv(HERE/'bund_curve_discount_rates.csv',index=False,float_format='%.7f')
    results=pd.DataFrame({'isin':df['isin'],'years':df.years,'published_dirty_price':y,
                  'fitted_ols':pred_ols,'fitted_tikhonov':pred_tik,'fitted_shape':pred_shape})
    for method,col in [('ols','fitted_ols'),('tikhonov','fitted_tikhonov'),('shape','fitted_shape')]:
        results[f'error_{method}']=results[col]-y
    results.to_csv(HERE/'bund_curve_fitted_prices.csv',index=False,float_format='%.6f')
    print('observations',len(df),'unknown discount factor knots',N,'matrix rank',np.linalg.matrix_rank(A),
          'condition number',np.linalg.cond(A))
    print('date',SETTLEMENT,'lambda',lam,'full dataset LOO RMSE',cv)
    print('training RMSE OLS',np.sqrt(np.mean((pred_ols-y)**2)),'Tikhonov',np.sqrt(np.mean((pred_tik-y)**2)),
          'shape',np.sqrt(np.mean((pred_shape-y)**2)))
    print('positive and monotone?', np.min(d_shape), np.max(np.diff(d_shape)))
    print('CV by method\n',stats_oof)
    print('knot yields percents 1,3,5,7,10yr\n',curve[curve.maturity_years.isin([1,3,5,7,10])][['maturity_years','yield_shape_pct','yield_tikhonov_pct','yield_ols_pct']].to_string(index=False))
    plt.figure(figsize=(7.7,4.25))
    plt.plot(GRID,-np.log(np.maximum(ols,1e-4))/GRID*100,':',label='МНК')
    plt.plot(GRID,ycurve,'--',label='Тихонов, LOOCV')
    plt.plot(GRID,yshape,'-',linewidth=2,label='Тихонов, ограничения')
    plt.xlabel('Срок до погашения, лет')
    plt.ylabel('Бескупонная доходность, % годовых')
    plt.title('Кривая по котировкам Bundesbank, 09.10.2026')
    plt.grid(alpha=.2)
    plt.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(HERE/'bund_curve_market_plot.pdf')
    plt.savefig(HERE/'bund_curve_market_plot.png',dpi=185)
    plt.close()
    return df,curve,stats_oof

if __name__=='__main__':
    run()
