#!/usr/bin/env bash
# =============================================================================
# run_fast.sh -- quick regression check (~10 min, serial, dolfinx 0.8)
#
# Reruns a cheap subset of the paper runs with the same options, into
# results/ (same paths as the paper runs), then compares exactly those outputs
# with reference/ (tests/check_regression.py).
#
#   bash tests/run_fast.sh                 # all parts
#   bash tests/run_fast.sh taylor map      # only some parts
#   bash tests/run_fast.sh --check-only    # only compare (outputs already there)
#
# Parts:
#   taylor  Taylor test in m = ln C                 forward, adjoint, Hessian, prior
#   prior   prior calibration, Case 2               prior assembly, calibration
#   map     MAP, Case 1, 0 % noise, Newton-CG       likelihood, objective, Newton-CG
#   uq      UQ, Case 2, 64 points                   eigensolver, variance, samples
#
# Not covered here (full runs): patient geometry (Case 3), plots and tables.
# Run from the repository root.
# =============================================================================
set -euo pipefail
export PYTHONUNBUFFERED=1
PYTHON=${PYTHON:-python}
RES=${RES:-results}

# the paper's Taylor run used --output-dir results/verification-log
if [ -d reference/verification-log ]; then TDIR=verification-log; else TDIR=verification; fi

CHECK_ONLY=0
PARTS=()
for a in "$@"; do
  case "$a" in
    --check-only) CHECK_ONLY=1 ;;
    taylor|prior|map|uq) PARTS+=("$a") ;;
    *) echo "unknown argument: $a"; sed -n '2,20p' "$0"; exit 1 ;;
  esac
done
[ ${#PARTS[@]} -eq 0 ] && PARTS=(taylor prior map uq)

PATTERNS=()
for p in "${PARTS[@]}"; do
  case "$p" in
    taylor)
      [ $CHECK_ONLY -eq 1 ] || "$PYTHON" -m verification.taylor_test_log --output-dir $RES/$TDIR
      PATTERNS+=("$TDIR/taylor_remainders_log") ;;
    prior)
      [ $CHECK_ONLY -eq 1 ] || "$PYTHON" -m priors.prior_calibration --mesh ellipsoid --order 2 \
          --log --m0 0.693147 --truth fibrosis --match-truth --output-dir $RES/priors/calib_case2
      PATTERNS+=("priors/calib_case2/calib_summary") ;;
    map)   # = run_noise_study.sh, Case 1, 0 % noise, Newton-CG phase
      D=$RES/ellipsoid/noise_study/newtoncg/noise_000
      if [ $CHECK_ONLY -eq 0 ]; then
        mkdir -p $D
        OUTPUT_DIR=$RES/ellipsoid/noise_study/forward "$PYTHON" -u -m drivers.map --mesh ellipsoid \
            --methods newtoncg --cases linear --gamma 6.22 --delta 9.85e-3 \
            --data-noise 0 --data-noise-seed 1234 --match-noise-std \
            --gtol 1e-6 --ftol 1e-12 --maxiter 1000 --output-dir $D 2>&1 | tee $D/run_linear.log
      fi
      PATTERNS+=("noise_study/newtoncg/noise_000/linear/") ;;
    uq)    # = run_uq_study.sh, Case 2, 64 points
      D=$RES/ellipsoid/uq
      if [ $CHECK_ONLY -eq 0 ]; then
        mkdir -p $D
        "$PYTHON" -u -m drivers.uq --mesh ellipsoid --case fibrosis --num-nodes 64 --k-eig 500 --data-noise 0 \
            --output-dir $D 2>&1 | tee $D/run_fibrosis.log
      fi
      PATTERNS+=("ellipsoid/uq/fibrosis/metrics_uq" "ellipsoid/uq/fibrosis/m_map"
                 "ellipsoid/uq/fibrosis/eigenvalues") ;;
  esac
done

echo
echo "=== regression check: ${PARTS[*]}"
"$PYTHON" -m tests.check_regression --results $RES --only "${PATTERNS[@]}"
