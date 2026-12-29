"""Minimal, spec-compliant glTF 2.0 binary (.glb) exporter using NumPy."""
import json
import struct
import numpy as np
from png_utils import encode_png


def _pad4(data: bytes, fill: bytes = b"\x00") -> bytes:
    rem = len(data) % 4
    if rem == 0:
        return data
    return data + fill * (4 - rem)


def write_glb(path: str, parts: list, materials: list, textures: dict = None) -> int:
    """
    Write a glTF 2.0 .glb file.

    parts: list of dicts:
      - name: str
      - positions: (N, 3) float32 (already in glTF Y-up space!)
      - normals:   (N, 3) float32
      - uvs:       (N, 2) float32
      - indices:   (M,) uint32
      - material:  int index into materials

    materials: list of glTF material dicts (pbrMetallicRoughness, etc.)
      Special keys allowed inside material:
      - _baseColorTexKey: key in `textures` dict
      - _metallicRoughnessTexKey: key in `textures` dict

    textures: dict mapping key -> HxWx3 or HxWx4 uint8 numpy array (PNG-encoded & embedded).
    """
    textures = textures or {}
    bin_chunks = []
    offset = 0

    def append_bytes(data: bytes) -> tuple:
        nonlocal offset
        padded = _pad4(data, b"\x00")
        start = offset
        bin_chunks.append(padded)
        offset += len(padded)
        return start, len(data)

    buffer_views = []
    accessors = []
    images = []
    gltf_textures = []
    tex_key_to_index = {}

    # Embed textures first
    for key, arr in textures.items():
        png_bytes = encode_png(arr)
        bv_offset, bv_len = append_bytes(png_bytes)
        bv_idx = len(buffer_views)
        buffer_views.append({
            "buffer": 0,
            "byteOffset": bv_offset,
            "byteLength": bv_len,
        })
        img_idx = len(images)
        images.append({
            "bufferView": bv_idx,
            "mimeType": "image/png",
            "name": key,
        })
        tex_idx = len(gltf_textures)
        gltf_textures.append({
            "sampler": 0,
            "source": img_idx,
            "name": key,
        })
        tex_key_to_index[key] = tex_idx

    # Build glTF materials (stripping helper keys)
    gltf_materials = []
    for mat in materials:
        m = {k: v for k, v in mat.items() if not k.startswith("_")}
        if "pbrMetallicRoughness" in m:
            m["pbrMetallicRoughness"] = dict(m["pbrMetallicRoughness"])
        else:
            m["pbrMetallicRoughness"] = {}
        bc_key = mat.get("_baseColorTexKey")
        if bc_key is not None and bc_key in tex_key_to_index:
            m["pbrMetallicRoughness"]["baseColorTexture"] = {
                "index": tex_key_to_index[bc_key]
            }
        mr_key = mat.get("_metallicRoughnessTexKey")
        if mr_key is not None and mr_key in tex_key_to_index:
            m["pbrMetallicRoughness"]["metallicRoughnessTexture"] = {
                "index": tex_key_to_index[mr_key]
            }
        gltf_materials.append(m)

    meshes = []
    nodes = []
    root_children = []

    for part in parts:
        pos = np.asarray(part["positions"], dtype=np.float32)
        nrm = np.asarray(part["normals"], dtype=np.float32)
        uv = np.asarray(part["uvs"], dtype=np.float32)
        idx = np.asarray(part["indices"], dtype=np.uint32).reshape(-1)

        if pos.shape[0] == 0 or idx.shape[0] == 0:
            continue

        # Normalize normals safely
        norms = np.linalg.norm(nrm, axis=-1, keepdims=True)
        nrm = np.where(norms > 1e-8, nrm / np.maximum(norms, 1e-8), np.array([0.0, 1.0, 0.0], dtype=np.float32))
        nrm = np.asarray(nrm, dtype=np.float32)

        # Position accessor
        p_off, p_len = append_bytes(pos.tobytes())
        p_bv = len(buffer_views)
        buffer_views.append({
            "buffer": 0, "byteOffset": p_off, "byteLength": p_len, "target": 34962
        })
        p_acc = len(accessors)
        accessors.append({
            "bufferView": p_bv,
            "componentType": 5126,  # FLOAT
            "count": int(pos.shape[0]),
            "type": "VEC3",
            "min": [float(x) for x in pos.min(axis=0)],
            "max": [float(x) for x in pos.max(axis=0)],
        })

        # Normal accessor
        n_off, n_len = append_bytes(nrm.tobytes())
        n_bv = len(buffer_views)
        buffer_views.append({
            "buffer": 0, "byteOffset": n_off, "byteLength": n_len, "target": 34962
        })
        n_acc = len(accessors)
        accessors.append({
            "bufferView": n_bv,
            "componentType": 5126,
            "count": int(nrm.shape[0]),
            "type": "VEC3",
        })

        # UV accessor
        u_off, u_len = append_bytes(uv.tobytes())
        u_bv = len(buffer_views)
        buffer_views.append({
            "buffer": 0, "byteOffset": u_off, "byteLength": u_len, "target": 34962
        })
        u_acc = len(accessors)
        accessors.append({
            "bufferView": u_bv,
            "componentType": 5126,
            "count": int(uv.shape[0]),
            "type": "VEC2",
        })

        # Index accessor
        i_off, i_len = append_bytes(idx.tobytes())
        i_bv = len(buffer_views)
        buffer_views.append({
            "buffer": 0, "byteOffset": i_off, "byteLength": i_len, "target": 34963
        })
        i_acc = len(accessors)
        accessors.append({
            "bufferView": i_bv,
            "componentType": 5125,  # UNSIGNED_INT
            "count": int(idx.shape[0]),
            "type": "SCALAR",
            "min": [int(idx.min())],
            "max": [int(idx.max())],
        })

        mesh_idx = len(meshes)
        meshes.append({
            "name": part["name"],
            "primitives": [{
                "attributes": {
                    "POSITION": p_acc,
                    "NORMAL": n_acc,
                    "TEXCOORD_0": u_acc,
                },
                "indices": i_acc,
                "material": int(part["material"]),
                "mode": 4,  # TRIANGLES
            }],
        })

        node_idx = len(nodes)
        nodes.append({
            "name": part["name"],
            "mesh": mesh_idx,
        })
        root_children.append(node_idx)

    # Optional parent root node so everything rotates cleanly as one aircraft
    root_idx = len(nodes)
    nodes.append({
        "name": "Su57_Felon",
        "children": root_children,
    })

    bin_blob = b"".join(bin_chunks)

    gltf = {
        "asset": {
            "version": "2.0",
            "generator": "GeoFS Su-57 Procedural Builder",
        },
        "scene": 0,
        "scenes": [{
            "name": "Su57_Scene",
            "nodes": [root_idx],
        }],
        "nodes": nodes,
        "meshes": meshes,
        "materials": gltf_materials,
        "accessors": accessors,
        "bufferViews": buffer_views,
        "buffers": [{
            "byteLength": len(bin_blob),
        }],
    }
    if gltf_textures:
        gltf["samplers"] = [{
            "magFilter": 9729,  # LINEAR
            "minFilter": 9987,  # LINEAR_MIPMAP_LINEAR
            "wrapS": 10497,     # REPEAT
            "wrapT": 10497,
        }]
        gltf["images"] = images
        gltf["textures"] = gltf_textures

    json_bytes = _pad4(json.dumps(gltf, separators=(",", ":")).encode("utf-8"), b" ")
    total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_blob)

    header = struct.pack("<III", 0x46546C67, 2, total_len)  # 'glTF', v2, len
    json_chunk = struct.pack("<II", len(json_bytes), 0x4E4F534A) + json_bytes  # 'JSON'
    bin_chunk = struct.pack("<II", len(bin_blob), 0x004E4942) + bin_blob  # 'BIN\0'

    with open(path, "wb") as f:
        f.write(header)
        f.write(json_chunk)
        f.write(bin_chunk)

    return total_len
