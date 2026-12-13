"""The starter: the one program of the machine's own system that stands
between the training image and the processor.

It runs outside the image's container and inside what the machine's launch
measurement covers. It reads the settings the machine was started with,
checks the GPUs, starts the image the system was built with, and is the only
program that can ask the processor for a signed report. Every report it gives
carries the settings it started with, so a report says whose machine it is.
"""
