SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

bash "${SCRIPT_DIR}/gen_demo.sh" flower test grid 16 True
bash "${SCRIPT_DIR}/gen_demo.sh" mug test grid 16 True
bash "${SCRIPT_DIR}/gen_demo.sh" egg test grid 9 True
bash "${SCRIPT_DIR}/gen_demo.sh" sauce test grid 9 True

bash "${SCRIPT_DIR}/gen_demo.sh" flower src random 1 True
bash "${SCRIPT_DIR}/gen_demo.sh" mug src random 1 True
bash "${SCRIPT_DIR}/gen_demo.sh" egg src random 1 True
bash "${SCRIPT_DIR}/gen_demo.sh" sauce src random 1 True
