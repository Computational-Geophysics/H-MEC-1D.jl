#!/bin/bash
# usage: run_lsa.sh MODE  -> runs/LSA_num_mMODE
m=$1
revision_analysis/run_case.sh LSA_num_m$m HMEC_RHEOLOGY=rate_strengthening HMEC_SETUP=lsa HMEC_LSA_L=0.05 HMEC_LSA_V=1e-2 HMEC_LSA_MODE=$m HMEC_LSA_AMP=1e4 HMEC_NY=801 HMEC_DTFIX=1e-6 HMEC_MAXSTEPS=${LSA_STEPS:-400}
