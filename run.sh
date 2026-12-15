#!/usr/bin/env bash
set -e

PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &> /dev/null && pwd)"
IN_ALT_SCREEN=0

PIPELINE_STEPS=("data.py" "analyze.py" "plot.py")

cleanup() {
    local exit_code=$?
    if [ $IN_ALT_SCREEN -eq 1 ]; then
        if [ $exit_code -ne 0 ] && [ $exit_code -ne 130 ] && [ -t 0 ]; then
            echo ""
            read -rp "an error occurs while running, press Enter to leave..."
        fi
        printf '\033[?1049l'
        IN_ALT_SCREEN=0
    fi
}

trap cleanup EXIT

run_stage() {
    local stage_label="$1"
    local rel_dir="$2"
    shift 2
    local scripts=("$@")
    local target_dir="$PROJECT_ROOT/$rel_dir"

    if [ ! -d "$target_dir" ]; then
        echo "[Error] cannot find directory $rel_dir" >&2
        exit 1
    fi

    for script in "${scripts[@]}"; do
        if [ ! -f "$target_dir/$script" ]; then
            echo "[Error] cannot find file $rel_dir/$script" >&2
            exit 1
        fi
    done

    printf '\033[?1049h'
    IN_ALT_SCREEN=1

    for script in "${scripts[@]}"; do
        printf '\033[H\033[2J'
        echo "start $stage_label"
        echo "running $script"
        .venv/bin/python "$target_dir/$script"
    done

    printf '\033[?1049l'
    IN_ALT_SCREEN=0
    echo "finish $stage_label"
}

run_data_wash() {
    local target_script="$1"
    if [ -n "$target_script" ]; then
        run_stage "data_wash" "data_wash" "$target_script"
        return
    fi

    shopt -s nullglob
    local files=("$PROJECT_ROOT/data_wash"/*.py)
    shopt -u nullglob

    if [ ${#files[@]} -eq 0 ]; then
        echo "[Error] cannot find any .py file" >&2
        exit 1
    fi

    local scripts=()
    for f in "${files[@]}"; do
        scripts+=("$(basename "$f")")
    done

    run_stage "data_wash" "data_wash" "${scripts[@]}"
}

run_part_group() {
    local group="$1"
    local subpart="$2"
    local script="$3"
    shift 3
    local all_subparts=("$@")

    if [ -z "$subpart" ]; then
        for sp in "${all_subparts[@]}"; do
            run_stage "$sp" "$group/$sp" "${PIPELINE_STEPS[@]}"
        done
    elif [ -z "$script" ]; then
        run_stage "$subpart" "$group/$subpart" "${PIPELINE_STEPS[@]}"
    else
        run_stage "$subpart" "$group/$subpart" "$script"
    fi
}

case "$1" in
    "")
        run_data_wash
        run_part_group "part1" "" "" "part1.1" "part1.2" "part1.3"
        # run_part_group "part2" "" "" "part2.1" "part2.2"
        # run_part_group "part3" "" "" "part3.1" "part3.2"
        ;;
    "data_wash")
        run_data_wash "$2"
        ;;
    "part1")
        run_part_group "part1" "$2" "$3" "part1.1" "part1.2" "part1.3"
        ;;
    # "part2")
    #     run_part_group "part2" "$2" "$3" "part2.1" "part2.2"
    #     ;;
    *)
        echo "usage: $0 [data_wash | part1 [part1.x [script.py]]]" >&2
        exit 1
        ;;
esac