import argparse

from supermimic.teleop.policy import export


def main():
  p = argparse.ArgumentParser()
  p.add_argument("--checkpoint", required=True)
  p.add_argument("--output", required=True)
  a = p.parse_args()
  print(export(a.checkpoint, a.output))


if __name__ == "__main__":
  main()
