#!/bin/bash
# Download the weights GeoTENET loads, at pinned revisions, into <models>.
#   setup/download_models.sh [--only name[,name]] [--list]
#   With tools.change_detection: live in the configuration also the building-table models (names cd_*; --only cd: all).
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../scripts/lib.sh"
geotenet_init
export HF_HUB_OFFLINE=0
ONLY="" LIST=false
while [[ $# -gt 0 ]]; do
    case "$1" in
        --only) ONLY=",$2,"; shift 2 ;;
        --list) LIST=true; shift ;;
        -h|--help) sed -n '2,4p' "$0"; exit 0 ;;
        *) echo "unknown argument $1" >&2; exit 2 ;;
    esac
done
# The agent env's huggingface-cli first: from huggingface_hub 1.0 on, a `huggingface-cli` found on PATH only prints
# that it is deprecated and exits 1.
HFCLI="$(p="$(env_prefix "$GEOTENET_ENV_AGENT")/bin/huggingface-cli"; [[ -x "$p" ]] && echo "$p" || command -v huggingface-cli || echo "$p")"

#  name        | Hugging Face repo                  | revision                                   | files (empty = all) | target
MODELS=(
  "qwen         |Qwen/Qwen3.8-27B                    |1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0|                                   |$QWEN_BASE_MODEL"
  "geotenet     |$GEOTENET_ADAPTERS_REPO            |207133a7d78b05bc3522d33c2345e85c23e4a65a|planner/* executor/* router/*      |$GEOTENET_ADAPTERS"
  "gdino        |ShilongLiu/GroundingDINO            |a94c9b567a2a374598f05c584e96798a170c56fb|groundingdino_swint_ogc.pth        |$MODELS_DIR/groundingdino"
  "lae_dino     |jaychempan/LAE-DINO                 |10696762e24c0305f803f126bbbe58bd89d9d94d|checkpoints/lae_dino_swint_lae1m-28ca3a15.pth|$MODELS_DIR/lae_dino"
  "rex_omni     |IDEA-Research/Rex-Omni              |0e5693d24657f6c0e091008dd6809bb1bd28988c|                                   |$MODELS_DIR/Rex-Omni"
  "sam3         |facebook/sam3                       |3c879f39826c281e95690f02c7821c4de09afae7|sam3.pt                            |$MODELS_DIR/sam3"
  "itc_ovad     |Guoting/ITC-OVAD                    |68c6c977ab01be6f8c8fcb478e5ca409263adc48|itc_ovad_lae1m.pth                 |$MODELS_DIR/itc_ovad"
  "rscovlm      |Qingyun/RSCoVLM-7B-2512             |be83f280331a174bf6352dfea44b7dd3f2f986b0|                                   |$MODELS_DIR/RSCoVLM-7B-2512"
  "sam2         |facebook/sam2.1-hiera-large         |665f8e2ad61cf5f53d65644ff27c8ee525124610|sam2.1_hiera_large.pt              |$MODELS_DIR/sam2"
  "hunyuan_ocr  |tencent/HunyuanOCR                  |47644ecc4fc854efa4f505155158831f36773ee4|                                   |$MODELS_DIR/HunyuanOCR"
  "cd_dinov3hot |kshitijrajsharma/dinov3-hot-buildings|3cb3e1299b0f48a5c2c6e484f3f18dfd90542f37|dinov3l_buildings.onnx LICENSE.md |$MODELS_DIR/change_detection/dinov3hot"
)
# tools.change_detection: live -- the xView2 weights from their GitHub releases and two torchvision ImageNet encoders
# (the xView2 model constructors load them before the checkpoints overwrite them).
#  name           | URL | sha256 | target (in <models>/change_detection)
CD_URLS=(
  "cd_xview2_1st|https://github.com/DIUx-xView/xView2_first_place/releases/download/final/split-weights-aa|a2357fb1a807a5584abcb6d6b818a73db16bbb99612f133d37ffc2765aa60484|downloads/split-weights-aa"
  "cd_xview2_1st|https://github.com/DIUx-xView/xView2_first_place/releases/download/final/split-weights-ab|a12d49d4346a071da992763b9c3a6f59250ad0a1540c4315f9ff53b25590c653|downloads/split-weights-ab"
  "cd_xview2_1st|https://github.com/DIUx-xView/xView2_first_place/releases/download/final/split-weights-ac|15a3149d6600320ca9fad7217194b850ea9383c91e9b4fecfa40326b1e595caa|downloads/split-weights-ac"
  "cd_xview2_1st|https://github.com/DIUx-xView/xView2_first_place/releases/download/final/split-weights-ad|8b396b41821baf5e4cb2dceb90defdfb3d03db9737689ba60a422ba81dd9d060|downloads/split-weights-ad"
  "cd_xview2_1st|https://github.com/DIUx-xView/xView2_first_place/releases/download/final/split-weights-ae|426b5a4c7ce456d5b346996a19a41aa6893a0fecadcf5d32329851f16f197ef6|downloads/split-weights-ae"
  "cd_xview2_2nd|https://github.com/selimsef/xview2_solution/releases/download/0.0.1/localization_densenet_unet_densenet161_3_0_best_dice|01a89e1820b664e348c6be646e8c48b8546f57c603b3247b84a5ce62413f0ca5|xview2_second_place/weights/localization_densenet_unet_densenet161_3_0_best_dice"
  "cd_xview2_2nd|https://github.com/selimsef/xview2_solution/releases/download/0.0.1/localization_densenet_unet_densenet161_3_1_best_dice|7b0238218e3f0242f28878ed88f532a69452c6e6f4bc79c61fe270bd50356519|xview2_second_place/weights/localization_densenet_unet_densenet161_3_1_best_dice"
  "cd_xview2_2nd|https://github.com/selimsef/xview2_solution/releases/download/0.0.1/localization_dpn_unet_dpn92_0_best_dice|b7d0601820801d237ffc5605ff370c94431d23ace6f42ec9bf7fb4279c543f86|xview2_second_place/weights/localization_dpn_unet_dpn92_0_best_dice"
  "cd_xview2_2nd|https://github.com/selimsef/xview2_solution/releases/download/0.0.1/localization_dpn_unet_dpn92_1_best_dice|a0acd7afff652be7f1feb578eff1290a7ed79174806c926984d4eb2ab6312328|xview2_second_place/weights/localization_dpn_unet_dpn92_1_best_dice"
  "cd_xview2_2nd|https://github.com/selimsef/xview2_solution/releases/download/0.0.1/localization_dpn_unet_dpn92_2_best_dice|6972c5797bffac72a7b21eb13e32d25c5d1a5e38c2de1d1711fe46a56fc961c3|xview2_second_place/weights/localization_dpn_unet_dpn92_2_best_dice"
  "cd_xview2_2nd|https://github.com/selimsef/xview2_solution/releases/download/0.0.1/localization_dpn_unet_dpn92_3_best_dice|7f95fc14117bad589aa24c17a61c7ddbe2a99e229f02ab5f8b7c0585f9ed3b42|xview2_second_place/weights/localization_dpn_unet_dpn92_3_best_dice"
  "cd_torchvision|https://download.pytorch.org/models/resnet34-b627a593.pth|b627a593bcbe140c234610266fe4f8ae95ea42fc881d091c9b6052e6b1d0590f|torch_home/hub/checkpoints/resnet34-b627a593.pth"
  "cd_torchvision|https://download.pytorch.org/models/densenet161-8d451a50.pth|8d451a50bad6b9a83f477126c443716882a17af26e94d338154b058fb2dfd359|torch_home/hub/checkpoints/densenet161-8d451a50.pth"
)
# sha256 of the single-file checkpoints.
declare -A SHA256=(
  [groundingdino/groundingdino_swint_ogc.pth]=3b3ca2563c77c69f651d7bd133e97139c186df06231157a64c507099c52bc799
  [lae_dino/lae_dino_swint_lae1m-28ca3a15.pth]=f7eb68d62fc4e2f038ec247fb83ba8a4cf09f9a4703a284d82a1ad1260b7a96f
  [sam3/sam3.pt]=9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e
  [itc_ovad/itc_ovad_lae1m.pth]=8f86c9f38bf9aa8b09d0cf87900194b02ba1e9f1854f471c433a7c374cb64c59
  [sam2/sam2.1_hiera_large.pt]=2647878d5dfa5098f2f8649825738a9345572bae2d4350a2468587ece47dd318
  [HunyuanOCR/model.safetensors]=632a1e082c4dd5a3284cf1ffcdba2fdaa06f435762c58c2f34aff0f3bd6c0249
  [GeoTENET-27B/planner/adapter_model.safetensors]=0bd45fc3e9c8e539598577c59754b957cf7ea75e95e49966fedc978192a42daa
  [GeoTENET-27B/executor/adapter_model.safetensors]=8f0fcf92f15b1a07fe823da48ceecddf755c5660945c264d3cbfc10a3c443c49
  [GeoTENET-27B/router/adapter_model.safetensors]=bbb53c23b0b720d80ac5164ed3014d882b3fd69370cf09a769b478e26f46c138
  [GeoTENET-27B/router/adapter_config.json]=2256918cef7c9b34d099e8df61e28eaf2eacd13ca74cbe40385af3101e38c03b
  [change_detection/dinov3hot/dinov3l_buildings.onnx]=e3f2333880a7f3c1741ecb7947903e559fe34ce17acdf3ec4ab985f79fb8c519
  [change_detection/dinov3hot/LICENSE.md]=25d122eb8f5b880fd23c736fb6ea8018ee45c12237e00b8a86d14c653904999e
  [change_detection/xview2_first_place/weights/dpn92_cls_cce_0_tuned_best]=56fa3817339de4a900abd61fc5fd44f57aba2dc843242709a28543961bdb5b8c
  [change_detection/xview2_first_place/weights/dpn92_cls_cce_1_tuned_best]=8c610a500b61b77244d1b637cc4fded895cf6b6a5581c73398a48e8320147903
  [change_detection/xview2_first_place/weights/dpn92_cls_cce_2_tuned_best]=46efb479e23153dfcdb17737d8508b799c50be25b8cf63451b386ed0c55ed912
  [change_detection/xview2_first_place/weights/dpn92_loc_0_tuned_best]=185092e8a2aad373f2001bf0fe0ac4fa4cfd23777f3f50026eaedb98ea9363d7
  [change_detection/xview2_first_place/weights/dpn92_loc_1_tuned_best]=9ec2c0375ac94f00c96441db0be208c1f6d22a13b2712fd6e233f731026e4fbe
  [change_detection/xview2_first_place/weights/dpn92_loc_2_tuned_best]=a493df275f4c4d130eb78d7e56bb1b0eac5bb407bb78f618dd9824bd257d3749
  [change_detection/xview2_first_place/weights/res34_cls2_0_tuned_best]=78ad19621ae6434b140b4de294cbd8ece5144460d065e68be810f668f619f6a7
  [change_detection/xview2_first_place/weights/res34_cls2_1_tuned_best]=e7ee2eae1bed1642b53a9866df24530c16dba5dad313dfc2f75b216a59c43887
  [change_detection/xview2_first_place/weights/res34_cls2_2_tuned_best]=072f721b3b06dd144a7736b6c12862d6b3196491c4be3e5e5f7edc03ef0c817a
  [change_detection/xview2_first_place/weights/res34_loc_0_1_best]=81458c591fabd5c14966712220fc396a0912f977edcae58affd8519216ca3ea0
  [change_detection/xview2_first_place/weights/res34_loc_1_1_best]=f368b7f11fa8b400a40ff84009ef3473fd9ed91311e31425d393804fbb584fda
  [change_detection/xview2_first_place/weights/res34_loc_2_1_best]=e761fcdf9687f7e2f791d148f0b9f518ac07a4f3ea3ec9032e086f3031ce6f21
  [change_detection/xview2_first_place/weights/res50_cls_cce_0_tuned_best]=fd367043b46294bf39c4de70fc35f3474713ee47be431118fc7b789ba97a481b
  [change_detection/xview2_first_place/weights/res50_cls_cce_1_tuned_best]=169594d102d90111d7c6bd89800c967152eff42a22f0cd08764ef0c4d7a6cf28
  [change_detection/xview2_first_place/weights/res50_cls_cce_2_tuned_best]=9b8e9635ee1d1b56dc8b89509fb89e24b49cd4752fa2bcdc76ac1fb9c964dca6
  [change_detection/xview2_first_place/weights/res50_loc_0_tuned_best]=a57275b8d2853c050cfc9f10cbc40bb942e25ab2674f62c393fd0f8670889432
  [change_detection/xview2_first_place/weights/res50_loc_1_tuned_best]=584716fb2f1757a5f124847ad76f7cfa30cd174dbd7862db904c100cfb1fa3d6
  [change_detection/xview2_first_place/weights/res50_loc_2_tuned_best]=4737c24037b6b45b3925cb7271287df1747d8c339a81d510072ce2fb1c525e5d
  [change_detection/xview2_first_place/weights/se154_cls_cce_0_tuned_best]=a9618f2d47e7f73582456e0e901c152aee8a40fef0a7898c43246f56394d0950
  [change_detection/xview2_first_place/weights/se154_cls_cce_1_tuned_best]=7a6b80e739a1504c5ba4957aa73bbfc60da415ca3d5c06442a9a63421835ffda
  [change_detection/xview2_first_place/weights/se154_cls_cce_2_tuned_best]=4d8396d3fefe253260ce46b6b98012ae6c83e7c2ae1c435d6b6c5f19e2166c66
  [change_detection/xview2_first_place/weights/se154_loc_0_1_best]=7ca4c52a68909299b9e9c1c95b3f2421bae4fc93d3d16a77baa341a8b9de7d17
  [change_detection/xview2_first_place/weights/se154_loc_1_1_best]=c45cf2e952b5902a0c6f1a0ae99cc93473e28947dd09b45e6f5b078226a1f764
  [change_detection/xview2_first_place/weights/se154_loc_2_1_best]=94d1669e18a27a8d5550489eac38f440231ba6b77d5595e913f11511e57c795e
  [change_detection/xview2_second_place/weights/localization_densenet_unet_densenet161_3_0_best_dice]=01a89e1820b664e348c6be646e8c48b8546f57c603b3247b84a5ce62413f0ca5
  [change_detection/xview2_second_place/weights/localization_densenet_unet_densenet161_3_1_best_dice]=7b0238218e3f0242f28878ed88f532a69452c6e6f4bc79c61fe270bd50356519
  [change_detection/xview2_second_place/weights/localization_dpn_unet_dpn92_0_best_dice]=b7d0601820801d237ffc5605ff370c94431d23ace6f42ec9bf7fb4279c543f86
  [change_detection/xview2_second_place/weights/localization_dpn_unet_dpn92_1_best_dice]=a0acd7afff652be7f1feb578eff1290a7ed79174806c926984d4eb2ab6312328
  [change_detection/xview2_second_place/weights/localization_dpn_unet_dpn92_2_best_dice]=6972c5797bffac72a7b21eb13e32d25c5d1a5e38c2de1d1711fe46a56fc961c3
  [change_detection/xview2_second_place/weights/localization_dpn_unet_dpn92_3_best_dice]=7f95fc14117bad589aa24c17a61c7ddbe2a99e229f02ab5f8b7c0585f9ed3b42
  [change_detection/torch_home/hub/checkpoints/resnet34-b627a593.pth]=b627a593bcbe140c234610266fe4f8ae95ea42fc881d091c9b6052e6b1d0590f
  [change_detection/torch_home/hub/checkpoints/densenet161-8d451a50.pth]=8d451a50bad6b9a83f477126c443716882a17af26e94d338154b058fb2dfd359
)

want() {   # the building-table models (cd_*) only with tools.change_detection: live, or when named (--only cd: all)
    if [[ "$1" == cd_* ]]; then
        [[ "$ONLY" == *",$1,"* || "$ONLY" == *",cd,"* || ( -z "$ONLY" && "${GEOTENET_CD_MODE:-cache}" == live ) ]]
    else
        [[ -z "$ONLY" || "$ONLY" == *",$1,"* ]]
    fi
}
# models.adapters pointing at a folder other than <models>/GeoTENET-27B that already holds a planner or executor: the
# user's own adapters, which are never overwritten by the released ones (nor checked against their sha256).
OWN_ADAPTERS=false
if [[ "$GEOTENET_ADAPTERS" != "$MODELS_DIR/GeoTENET-27B" && ( -e "$GEOTENET_ADAPTERS/planner" || -e "$GEOTENET_ADAPTERS/executor" ) ]]; then
    OWN_ADAPTERS=true
fi
trim() { local s="$1"; s="${s#"${s%%[![:space:]]*}"}"; echo "${s%"${s##*[![:space:]]}"}"; }

for row in "${MODELS[@]}"; do
    IFS='|' read -r name repo rev files target <<<"$row"
    name="$(trim "$name")" repo="$(trim "$repo")" rev="$(trim "$rev")" files="$(trim "$files")" target="$(trim "$target")"
    if $LIST; then printf '%-12s %-34s %-12s -> %s\n' "$name" "$repo" "${rev:0:12}" "$target"; continue; fi
    want "$name" || continue
    if [[ "$name" == geotenet ]] && $OWN_ADAPTERS; then
        echo "== geotenet: $GEOTENET_ADAPTERS (models.adapters) already holds adapters: not overwritten"; continue
    fi
    if [[ "$repo" == "<"* ]]; then
        echo "no adapters repository" >&2; exit 2
    fi
    echo "== $name: $repo@$rev -> $target"
    mkdir -p "$target"
    # File names right after the repo id: huggingface-cli (argparse, huggingface_hub < 1.0) rejects them after options.
    args=(download "$repo")
    patterns=()
    # shellcheck disable=SC2206
    [[ -z "$files" ]] || patterns=($files)
    if [[ -n "$files" && "$files" != *"*"* ]]; then args+=("${patterns[@]}"); fi
    args+=(--revision "$rev" --local-dir "$target")
    if [[ "$files" == *"*"* ]]; then args+=(--include "${patterns[@]}"); fi
    "$HFCLI" "${args[@]}"
done
if $LIST; then
    echo "bert         google-bert/bert-base-uncased      86b5e0934494 -> \$HF_HUB_CACHE (as bert-base-uncased)"
    echo "cd_xview2_1st DIUx-xView/xView2_first_place release final -> $MODELS_DIR/change_detection/xview2_first_place/weights"
    echo "cd_xview2_2nd selimsef/xview2_solution release 0.0.1    -> $MODELS_DIR/change_detection/xview2_second_place/weights"
    echo "cd_torchvision download.pytorch.org (resnet34, densenet161) -> $MODELS_DIR/change_detection/torch_home"
    echo "(cd_*: with tools.change_detection: live, or --only cd)"
    exit 0
fi
# LAE-DINO's checkpoint sits in checkpoints/ on the hub.
if [[ -f "$MODELS_DIR/lae_dino/checkpoints/lae_dino_swint_lae1m-28ca3a15.pth" ]]; then
    mv "$MODELS_DIR/lae_dino/checkpoints/lae_dino_swint_lae1m-28ca3a15.pth" "$MODELS_DIR/lae_dino/"
fi
if want bert; then
    echo "== bert-base-uncased (text encoder of GroundingDINO and LAE-DINO) -> $HF_HUB_CACHE"
    "$HFCLI" download bert-base-uncased --revision 86b5e0934494bd15c9632b12f734a8a67f723594 --cache-dir "$HF_HUB_CACHE"
    # The detectors load "bert-base-uncased" by name with HF_HUB_OFFLINE=1, which resolves the "main" reference; a
    # download by commit does not write it, so point "main" at the pinned commit.
    mkdir -p "$HF_HUB_CACHE/models--bert-base-uncased/refs"
    printf '%s' 86b5e0934494bd15c9632b12f734a8a67f723594 > "$HF_HUB_CACHE/models--bert-base-uncased/refs/main"
fi

# tools.change_detection: live. fetch_url <url> <sha256> <target>: download unless the target has that sha256.
CD_DIR="$MODELS_DIR/change_detection"
fetch_url() {
    if [[ -f "$3" && "$(sha256sum "$3" | cut -d' ' -f1)" == "$2" ]]; then return 0; fi
    mkdir -p "$(dirname "$3")"
    curl -fL --retry 3 -o "$3.part" "$1"
    if [[ "$(sha256sum "$3.part" | cut -d' ' -f1)" != "$2" ]]; then
        echo "MISMATCH  $1 (removed)" >&2; rm -f "$3.part"; return 1
    fi
    mv "$3.part" "$3"
}
first_place_ok() {   # the 24 first-place weights are there with their sha256
    local rel
    for rel in "${!SHA256[@]}"; do
        [[ "$rel" == change_detection/xview2_first_place/* ]] || continue
        [[ -f "$MODELS_DIR/$rel" && "$(sha256sum "$MODELS_DIR/$rel" | cut -d' ' -f1)" == "${SHA256[$rel]}" ]] || return 1
    done
}
for name in cd_xview2_1st cd_xview2_2nd cd_torchvision; do
    want "$name" || continue
    if [[ "$name" == cd_xview2_1st ]] && first_place_ok; then
        echo "== $name: $CD_DIR/xview2_first_place/weights already complete"; continue
    fi
    echo "== $name -> $CD_DIR"
    for row in "${CD_URLS[@]}"; do
        IFS='|' read -r n url sum rel <<<"$row"
        if [[ "$n" == "$name" ]]; then fetch_url "$url" "$sum" "$CD_DIR/$rel"; fi
    done
    if [[ "$name" == cd_xview2_1st ]]; then
        # the release's 5 parts make one weights.tar.gz (weights/<24 files>); the parts are removed once extracted
        mkdir -p "$CD_DIR/xview2_first_place"
        cat "$CD_DIR"/downloads/split-weights-a? | tar -xz -C "$CD_DIR/xview2_first_place"
        first_place_ok || { echo "MISMATCH  xView2 1st-place weights after extraction" >&2; exit 1; }
        rm -f "$CD_DIR"/downloads/split-weights-a?
    fi
done

echo "== checking sha256"
status=0
for rel in "${!SHA256[@]}"; do
    file="$MODELS_DIR/$rel"
    [[ "$rel" == GeoTENET-27B/* ]] && file="$GEOTENET_ADAPTERS/${rel#GeoTENET-27B/}"
    [[ "$rel" == GeoTENET-27B/planner/* || "$rel" == GeoTENET-27B/executor/* ]] && $OWN_ADAPTERS && continue
    [[ -f "$file" ]] || continue
    if [[ "$(sha256sum "$file" | cut -d' ' -f1)" == "${SHA256[$rel]}" ]]; then
        echo "ok        $rel"
    else
        echo "MISMATCH  $rel" >&2; status=1
    fi
done
exit "$status"
