from omegaconf import OmegaConf
import hydra
import pathlib
import sys

# Ensure demo-generation layout is discoverable when running as a script
_THIS_DIR = pathlib.Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parent.parent
_SRC_ROOT = _REPO_ROOT / "demo-generation"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from demogen import DemoGen


_CONFIG_PATH = _SRC_ROOT / "config"


@hydra.main(
    version_base=None,
    config_path=str(_CONFIG_PATH)
)
def main(cfg: OmegaConf):
    OmegaConf.resolve(cfg)

    cls = hydra.utils.get_class(cfg._target_)
    generator: DemoGen = cls(cfg)
    generator.generate_demo()


if __name__ == "__main__":
    main()
