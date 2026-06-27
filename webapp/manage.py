#!/usr/bin/env python
"""Django's command-line utility for administrative tasks."""

import os
import sys


def main():
    """Run administrative tasks.

    Sets the default Django settings module to 'webapp.settings'
    and executes the command-line utility for managing the Django project.
    """
    # Set the default settings module for the Django project
    os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'webapp.settings')

    try:
        # Import Django's management command execution function
        from django.core.management import execute_from_command_line
    except ImportError as exc:
        # Provide a helpful error message if Django is not installed
        raise ImportError(
            "Couldn't import Django. Are you sure it's installed and "
            "available on your PYTHONPATH environment variable? Did you "
            "forget to activate a virtual environment?"
        ) from exc

    # Execute the management command with the provided arguments
    execute_from_command_line(sys.argv)


if __name__ == '__main__':
    main()
