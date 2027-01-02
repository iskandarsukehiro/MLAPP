# 🔬 OptoSense — Optoelectronic Defect Detection

OptoSense is a web application for inspecting optoelectronic manufacturing units, flagging potential defects, and identifying defect types. You can inspect units one by one or upload a CSV file to process a full batch.

## How to Use

### 1. Adjust Sensitivity (Sidebar)
Use the **Defect Decision Threshold** slider in the left sidebar to control how strict the inspection is. Lower values flag more units as defective; higher values are more conservative.

### 2. Manual Single-Unit Input
1. Open the **Manual Single-Unit Input** tab.
2. Enter a **Unit ID** (optional) and adjust the parameters and measurements for the unit.
3. Click **Predict Single Unit** to view the inspection status (**Good** or **Defective**), defect probability, and predicted defect type.

### 3. Batch CSV Upload
1. Open the **Batch CSV Upload** tab and upload a `.csv` file.
2. Click **Run Batch Predictions** to score all units in the file.
3. Review the summary metrics, defect breakdown chart, and filterable results table.
4. Click **Download Predictions CSV** to save the results.
