# Phase 2 run: rule engine on IDRiD graded images (perception -> scene graph -> rules -> metrics)
#
#   conda activate neuro_dr
#   cd E:\NeuroDR
#   powershell -ExecutionPolicy Bypass -File .\run_phase2.ps1            # full run (test + train, with tuning)
#   powershell -ExecutionPolicy Bypass -File .\run_phase2.ps1 -Quick     # test images only, default thresholds
#
# Stops at the first failing step and prints which one.
param([switch]$Quick)

function Step($name, $cmd) {
    Write-Host "`n=== $name ===" -ForegroundColor Cyan
    $t = Get-Date
    Invoke-Expression $cmd
    if ($LASTEXITCODE -ne 0) {
        Write-Host "FAILED at step: $name  (copy the error above and send it)" -ForegroundColor Red
        exit 1
    }
    Write-Host ("done in {0:N1} min" -f ((Get-Date) - $t).TotalMinutes) -ForegroundColor Green
}

Step "0. Rule unit tests" "python -m tests.test_rules"
Step "1. Lesions: IDRiD graded TEST images (103)" "python -m src.perception.predict_lesions --subset grading --source IDRiD --split test"
if (-not $Quick) {
    Step "2. Lesions: IDRiD graded TRAIN images (413)" "python -m src.perception.predict_lesions --subset grading --source IDRiD --split train"
}
Step "3. Landmarks: optic disc + fovea" "python -m src.perception.train_landmarks --predict --subset grading --source IDRiD"
Step "4. Scene graphs" "python -m src.scene.build_scene_graph --variant pred --run unet_r34 --subset grading --source IDRiD --landmarks model"
if (-not $Quick) {
    Step "5. Tune rule thresholds on TRAIN only" "python -m src.symbolic.tune --variant pred_unet_r34"
}
Step "6. Execute the rulebook" "python -m src.symbolic.run_engine --variant pred_unet_r34"
Step "7. Evaluate on TEST" "python -m src.symbolic.evaluate --variant pred_unet_r34 --split test"

Write-Host "`nAll steps finished. Open the results with:  streamlit run app/visualizer.py" -ForegroundColor Green
