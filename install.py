"""Forge runs this at every start. Auto mask needs ultralytics; nothing else here does."""
import importlib.util


def main():
    # Any installed version is left alone: ADetailer manages its own minimum.
    if importlib.util.find_spec('ultralytics') is not None:
        return
    try:
        import launch
        # Uses Forge's Python and package index, and does nothing with --skip-install.
        launch.run_pip('install "ultralytics>=8.3.75"', 'ultralytics for Anima Regional Attention (auto mask)')
    except Exception as e:
        print(f'[Regional Attn] could not install ultralytics; only auto mask is unavailable: {e}')


if __name__ == '__main__':
    main()
