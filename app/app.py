
from app.dashboard import create_dashboard


def main():

    dashboard = create_dashboard()

    dashboard.launch(
        server_name="127.0.0.1",
        server_port=7860,
        show_error=True,
    )


if __name__ == "__main__":
    main()
