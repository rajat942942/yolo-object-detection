# YOLO Object Detection Lab

A small, reproducible object-detection starter focused on bounding-box evaluation and optional Ultralytics YOLO inference. No pretrained weights or image dataset are bundled.

## Setup

Requires Python 3.10+.

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
python -m pytest
```

For model inference only, install the optional extra with `python -m pip install -r requirements-yolo.txt`, obtain a licensed model/weights independently, and run:

```bash
python -m detection.infer --weights /path/to/weights.pt --source /path/to/image.jpg
```

The sample evaluation command reads JSON fixture boxes and reports the measured mean IoU:

```bash
python -m detection.evaluate examples/boxes.json
```

## Data, licensing, and limitations

The checked-in JSON is a hand-authored geometric fixture, not image data. No external dataset, images, labels, or trained weights are redistributed. Before evaluating real imagery, document the dataset's source, license, consent/privacy constraints, annotation format, and split methodology. IoU on the tiny fixture is not a detection benchmark. The inference integration is not exercised by the default tests.

## Configuration and AI assistance

No secrets are required. Pass local paths as CLI options; never commit weights, images, or private datasets. Dev/SIT/UAT/prod deployment configuration is intentionally left to the consuming application. Initial code and documentation were AI-assisted and reviewed against included unit tests; those tests cover geometry and file validation, not model accuracy, license compliance, or the optional Ultralytics integration. Review generated content before use.

## License

MIT for repository code. External model weights and datasets retain their own licenses.
