import os
from app.dashboard import create_dashboard


def main():
    dashboard = create_dashboard()

    dashboard.launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT", 7860)),
        show_error=True,
    )


if __name__ == "__main__":
    main()