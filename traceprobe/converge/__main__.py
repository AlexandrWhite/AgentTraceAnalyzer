"""Launch the Converge Gradio app via `python -m traceprobe.converge`."""

from .app import build_ui


def main():
    app = build_ui()
    app.launch()


if __name__ == "__main__":
    main()
