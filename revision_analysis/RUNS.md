# Simulations of the paper

Every dynamic simulation is run from the repository root with

    revision_analysis/run_case.sh NAME VAR=value ...

which runs `src/h_mec_1D.jl` with the listed environment variables and writes to `runs/NAME/`
the `EVO_*.txt` evolution files, `fault.txt`, the `h_mec__*.jld2` checkpoints, `log.txt`, and `meta.txt`
with the commit and the settings. Variables that are not set keep their default, which is the reference setup.

| Run | Figure | Settings |
|---|---|---|
| RS_ref | 5, 6, 10, 11 | `HMEC_RHEOLOGY=rate_strengthening` |
| RS_mesh_b100, RS_mesh_b25 | 6, Table 2 | as RS_ref with `HMEC_BMIN=0.0001` and `HMEC_BMIN=0.000025` |
| RS_ctrl_nodarcyinertia | 6c | as RS_ref with `HMEC_DARCY_INERTIA=0` |
| RS_ctrl_frozenpeff | 6c | as RS_ref with `HMEC_FREEZE_PEFF=1 HMEC_MAXSTEPS=5000` |
| RS_nodil | Sec. 4.7 | as RS_ref with `HMEC_DILAT=0 HMEC_STOP_DECAY=3` |
| RS_k4 | 10 | as RS_ref with `HMEC_PERM=4e-18 HMEC_STOP_DECAY=3` |
| SSE_k4.1e-18 ... SSE_k1e-17 | 11a,b | as RS_ref with `HMEC_PERM=k HMEC_STOP_DECAY=3`, k = 4.1, 4.2, 4.3, 4.4, 4.7, 5, 6, 7, 10 x 1e-18 |
| DIL_x | 11c-f | as RS_ref with `HMEC_DILAT=x HMEC_STOP_DECAY=3 HMEC_MAXSTEPS=8000`, x = 0.01, 0.02, 0.025, 0.028, 0.0285, 0.0288, 0.029, 0.03, 0.1, 0.3 |
| DIL_0.0288_cont | 11 | DIL_0.0288 restarted from its checkpoint: `HMEC_RESTART=runs/DIL_0.0288/h_mec__0002200.jld2` |
| RSF_uni_ny401 ... ny1601 | 4 | `HMEC_RHEOLOGY=rate_and_state HMEC_SETUP=lsa HMEC_LSA_L=0.05 HMEC_LSA_V=1e-2 HMEC_RSF_L=2e-5 HMEC_NY=n`, n = 401, 801, 1001, 1601 |
| LSA_num_m0 ... m32 | 8 | `revision_analysis/run_lsa.sh n`, n = 0 (unperturbed), 4, 8, 12, 16, 17, 20, 24, 32 |
| Couette sweep | 7 | `COUETTE_VXPOW="-1.0:-0.2:-14.0" julia --project=. analysis/1D_steady_state.jl` |
| Couette, fixed half-layer | 7e,f | as above with `COUETTE_YSIZE=1.0` (V from 1e-1 to 1e-7 m/s) and `COUETTE_YSIZE=31.6227766` (V from 1e-4 to 1e-10 m/s) |

`HMEC_DILAT` is the plastic-strain argument of the dilation-angle relation of Zhao and Cai (2010).
The paper quotes the resulting angle at 60 MPa effective pressure (0.003 degrees for the default 1.5e-4).

`HMEC_STOP_DECAY` and `HMEC_STOP_PLATEAU` end a simulation once the event peak has passed. Simulations that
end while the slip rate is still rising are plotted as lower bounds in Fig. 11.
