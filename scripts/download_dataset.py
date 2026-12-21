"""Download the dataset (Roboflow Universe, version 14) in YOLO format into ./data

The key is read from the ROBOFLOW_API_KEY environment variable, or asked for
with a hidden prompt if that is not set. Never commit it.
    PowerShell:  $env:ROBOFLOW_API_KEY = "your_key"
    bash:        export ROBOFLOW_API_KEY=your_key
"""
import getpass
import os

from roboflow import Roboflow

WORKSPACE = "accident-and-nonaccident"
PROJECT = "accident-and-non-accident-label-image-dataset"
VERSION = 14

key = os.environ.get("ROBOFLOW_API_KEY") or getpass.getpass("Roboflow API key (input hidden): ").strip()
if not key:
    raise SystemExit("No API key given.")

rf = Roboflow(api_key=key)
dataset = rf.workspace(WORKSPACE).project(PROJECT).version(VERSION).download("yolov11", location="data")
print("Dataset ready at", dataset.location)
