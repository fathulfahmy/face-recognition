# Face Recognition

Real-time face recognition built with OpenCV, YOLO person detection, and face_recognition, with a DeepFace alternative.

## Quick Start

Add one folder per person with face images to `face_recognition_db/`, then run:

```bash
uv sync
uv run python app/main.py
```

Press `q` to close the camera window.

## Features

- **Live webcam recognition** - Detects people with YOLO11 pose, crops each person, and matches faces against the local face database.
- **Pluggable recognition services** - Ships face_recognition and DeepFace service implementations behind a shared interface.

## Communication

[GitHub Discussions](https://github.com/fathulfahmy/face-recognition/discussions) and [LinkedIn](https://www.linkedin.com/in/fathulfahmy) are available.

## Contributing

Contributions Welcome! You can contribute in the following ways.

- Create an Issue - [Propose a new feature](https://github.com/fathulfahmy/face-recognition/issues/new?template=feature-request.yml). [Report a bug](https://github.com/fathulfahmy/face-recognition/issues/new?template=bug-report.yml).
- Share - Share your thoughts on blog, social media, and others.
- Sponsor - Support the maintainers through GitHub Sponsors: [@fathulfahmy](https://github.com/sponsors/fathulfahmy).

For more details, see [CONTRIBUTING.md](CONTRIBUTING.md).

## Contributors

Thanks to [all contributors](https://github.com/fathulfahmy/face-recognition/graphs/contributors)!

## Authors

[Fathul Fahmy](https://github.com/fathulfahmy)

## License

Distributed under the MIT License. See [LICENSE](LICENSE) for more information.
