#!/bin/bash
# Copyright (c) 2026-2027 zh
# 在 x86 Linux 下用伪终端、合成反馈和零输出模型测试，不连接机器人。
# 用法：在仓库根目录运行 bash tests/check_backflip.sh，需要 Python onnx 和 g++。
set -eu
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
flags=(-std=c++17 -O2 -pthread -Ithird_party/eigen -Itypes -Iinterface/user_command)
g++ "${flags[@]}" tests/backflip_keyboard.cpp -lutil -o "$tmp/keyboard"
timeout 10 "$tmp/keyboard"
ort="$PWD/third_party/onnxruntime/x86"
g++ "${flags[@]}" -Iinterface/robot -Iutils -Istate_machine -Irun_policy -I"$ort/include" \
    tests/backflip_state.cpp run_policy/lite3_test_policy_runner_onnx.cpp state_machine/parameters/lite3_control_parameters.cpp \
    -L"$ort/lib" -Wl,-rpath,"$ort/lib" -lonnxruntime -o "$tmp/check"
mkdir -p "$tmp/build" "$tmp/policy/ppo"
cd "$tmp/build"
../check missing
echo invalid > ../policy/ppo/lite3_backflip.onnx
../check invalid
python - <<'PY'
import onnx
from onnx import helper as h
x = h.make_tensor_value_info('observation', onnx.TensorProto.FLOAT, [1,60])
y = h.make_tensor_value_info('action', onnx.TensorProto.FLOAT, [1,12])
w = h.make_tensor('weights', onnx.TensorProto.FLOAT, [60,12], [0.0]*720)
graph = h.make_graph([h.make_node('MatMul',['observation','weights'],['action'])], 'test', [x], [y], [w])
onnx.save(h.make_model(graph,opset_imports=[h.make_opsetid('',13)],ir_version=8),'../policy/ppo/lite3_backflip.onnx')
PY
../check
