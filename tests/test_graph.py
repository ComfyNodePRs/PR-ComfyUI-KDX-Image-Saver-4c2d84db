"""Reading the settings of an image from different kinds of workflows."""

import json

from kdx_image_saver import graph


def node(kind, **inputs):
    return {"class_type": kind, "inputs": inputs}


def simple(**changes):
    g = {
        "1": node("CheckpointLoaderSimple", ckpt_name="sdxl/base.safetensors"),
        "2": node(
            "LoraLoader",
            model=["1", 0],
            clip=["1", 1],
            lora_name="style.safetensors",
            strength_model=0.8,
            strength_clip=1.0,
        ),
        "3": node("CLIPTextEncode", clip=["2", 1], text="a red cube"),
        "4": node("CLIPTextEncode", clip=["2", 1], text="blurry"),
        "5": node("EmptyLatentImage", width=1024, height=768, batch_size=1),
        "6": node(
            "KSampler",
            model=["2", 0],
            positive=["3", 0],
            negative=["4", 0],
            latent_image=["5", 0],
            seed=7,
            steps=20,
            cfg=6.5,
            sampler_name="euler",
            scheduler="karras",
            denoise=1.0,
        ),
        "7": node("VAEDecode", samples=["6", 0], vae=["1", 2]),
        "9": node("KDX_Save_Image", images=["7", 0]),
    }
    g.update(changes)
    return g


def test_simple_workflow():
    r = graph.read(simple(), 9)
    assert r["settings"] == {
        "sampler": "euler",
        "scheduler": "karras",
        "seed": 7,
        "steps": 20,
        "cfg": 6.5,
        "denoise": 1.0,
    }
    assert (r["positive"], r["negative"]) == ("a red cube", "blurry") and r["missing"] == []
    assert r["files"] == [
        {"kind": "lora", "name": "style.safetensors", "strength": 0.8},
        {"kind": "model", "name": "sdxl/base.safetensors"},
    ]


def test_other_branches_do_not_count():
    g = simple(
        **{
            "20": node("CheckpointLoaderSimple", ckpt_name="other.safetensors"),
            "21": node(
                "KSampler",
                model=["20", 0],
                positive=["3", 0],
                negative=["4", 0],
                latent_image=["5", 0],
                seed=1,
                steps=1,
                cfg=1.0,
                sampler_name="lcm",
                scheduler="simple",
                denoise=1.0,
            ),
        }
    )
    r = graph.read(g, "9")
    assert r["settings"]["steps"] == 20 and all(f["name"] != "other.safetensors" for f in r["files"])


def test_values_from_connected_nodes_and_made_during_the_run():
    g = simple(
        **{
            "30": node("PrimitiveInt", value=99),
            "31": node("PrimitiveStringMultiline", value="from a node"),
            "32": node("KDX_LLM_Chat", prompt="write something", client=["40", 0]),
        }
    )
    g["6"]["inputs"]["seed"] = ["30", 0]
    g["3"]["inputs"]["text"] = ["31", 0]
    g["4"]["inputs"]["text"] = ["32", 0]
    r = graph.read(g, 9)
    assert r["settings"]["seed"] == 99 and r["positive"] == "from a node"
    assert r["negative"] is None  # never the question to the LLM instead of its answer
    assert r["missing"] == ["negative prompt (made by “KDX_LLM_Chat” during the run)"]


def test_concatenated_text():
    g = simple(
        **{
            "31": node("StringConcatenate", string_a="a cat", string_b=["33", 0], delimiter=", "),
            "33": node("PrimitiveString", value="at night"),
        }
    )
    g["3"]["inputs"]["text"] = ["31", 0]
    assert graph.read(g, 9)["positive"] == "a cat, at night"


def test_flux_custom_sampling():
    g = {
        "1": node("UNETLoader", unet_name="flux1-dev.safetensors", weight_dtype="default"),
        "2": node("DualCLIPLoader", clip_name1="t5.safetensors", clip_name2="clip_l.safetensors", type="flux"),
        "3": node("CLIPTextEncodeFlux", clip=["2", 0], clip_l="a fox", t5xxl="a fox", guidance=3.5),
        "4": node("BasicGuider", model=["1", 0], conditioning=["3", 0]),
        "5": node("RandomNoise", noise_seed=123),
        "6": node("KSamplerSelect", sampler_name="dpmpp_2m"),
        "7": node("BasicScheduler", model=["1", 0], scheduler="beta", steps=28, denoise=1.0),
        "8": node("EmptySD3LatentImage", width=512, height=512, batch_size=1),
        "10": node(
            "SamplerCustomAdvanced",
            noise=["5", 0],
            guider=["4", 0],
            sampler=["6", 0],
            sigmas=["7", 0],
            latent_image=["8", 0],
        ),
        "11": node("VAELoader", vae_name="ae.safetensors"),
        "12": node("VAEDecode", samples=["10", 0], vae=["11", 0]),
        "13": node("KDX_Save_Image", images=["12", 0]),
    }
    r = graph.read(g, 13)
    assert r["settings"] == {
        "sampler": "dpmpp_2m",
        "scheduler": "beta",
        "seed": 123,
        "steps": 28,
        "denoise": 1.0,
        "cfg": 1.0,
        "guidance": 3.5,
    }
    assert r["positive"] == "a fox" and r["negative"] == "" and r["missing"] == []
    assert [(f["kind"], f["name"]) for f in r["files"]] == [
        ("model", "flux1-dev.safetensors"),
        ("vae", "ae.safetensors"),
        ("clip", "t5.safetensors"),
        ("clip", "clip_l.safetensors"),
    ]


def test_one_node_that_encodes_both_prompts():
    g = simple(
        **{
            "3": node(
                "TextEncodeQwenImage21", clip=["2", 1], prompt="watercolor", negative_prompt="ugly", resolution=1024
            )
        }
    )
    g["6"]["inputs"].update(positive=["3", 0], negative=["3", 1], latent_image=["3", 2])
    r = graph.read(g, 9)
    assert (r["positive"], r["negative"]) == ("watercolor", "ugly")


def test_zeroed_negative_and_controlnet():
    g = simple(
        **{
            "4": node("ConditioningZeroOut", conditioning=["3", 0]),
            "40": node("ControlNetLoader", control_net_name="depth.safetensors"),
            "41": node(
                "ControlNetApplyAdvanced",
                positive=["3", 0],
                negative=["4", 0],
                control_net=["40", 0],
                image=["42", 0],
                strength=1.0,
            ),
            "42": node("LoadImage", image="x.png"),
        }
    )
    g["6"]["inputs"].update(positive=["41", 0], negative=["41", 1])
    r = graph.read(g, 9)
    assert (r["positive"], r["negative"]) == ("a red cube", "")
    assert {"kind": "controlnet", "name": "depth.safetensors"} in r["files"]


def test_hires_pass_reports_the_first_sampler():
    g = simple(
        **{
            "50": node("UpscaleModelLoader", model_name="4x.pth"),
            "51": node("LatentUpscale", samples=["6", 0], width=2048, height=2048),
            "52": node(
                "KSampler",
                model=["2", 0],
                positive=["3", 0],
                negative=["4", 0],
                latent_image=["51", 0],
                seed=8,
                steps=9,
                cfg=2.0,
                sampler_name="lcm",
                scheduler="simple",
                denoise=0.4,
            ),
        }
    )
    g["7"]["inputs"]["samples"] = ["52", 0]
    g["8"] = node("ImageUpscaleWithModel", image=["7", 0], upscale_model=["50", 0])
    g["9"]["inputs"]["images"] = ["8", 0]
    r = graph.read(g, 9)
    assert r["settings"]["steps"] == 20 and {"kind": "upscaler", "name": "4x.pth"} in r["files"]


def test_lora_stacks():
    g = simple(
        **{
            "2": node(
                "Power Lora Loader (rgthree)",
                model=["1", 0],
                clip=["1", 1],
                lora_1={"on": True, "lora": "a.safetensors", "strength": 0.5},
                lora_2={"on": False, "lora": "b.safetensors", "strength": 1},
            )
        }
    )
    assert [f for f in graph.read(g, 9)["files"] if f["kind"] == "lora"] == [
        {"kind": "lora", "name": "a.safetensors", "strength": 0.5}
    ]
    g["2"] = node(
        "Stack",
        model=["1", 0],
        lora_name_1="a.safetensors",
        strength_1=0.3,
        lora_name_2="None",
        strength_2=1.0,
        lora_name_3="c.safetensors",
        strength_3=0.0,
    )
    assert [f for f in graph.read(g, 9)["files"] if f["kind"] == "lora"] == [
        {"kind": "lora", "name": "a.safetensors", "strength": 0.3}
    ]


def test_kdx_sweep_values_win_over_the_widgets():
    combo = json.dumps({"values": {"sampler": "heun", "steps": 33, "custom_text": "night :: a city at night"}})
    g = simple(**{"60": node("KDX_Sweep", custom_text="base", combo=combo)})
    g["6"] = node("KDX_KSampler", **{**g["6"]["inputs"], "sweep_info": ["60", 0]})
    g["3"]["inputs"]["text"] = ["60", 3]
    r = graph.read(g, 9)
    assert (r["settings"]["sampler"], r["settings"]["steps"], r["positive"]) == ("heun", 33, "a city at night")
    g["61"] = node("KDX_Sweep_Values", sampler_name="euler", scheduler="simple", steps=5, sweep_info=["60", 0])
    g["6"] = node("KSampler", **{**simple()["6"]["inputs"], "steps": ["61", 2], "sampler_name": ["61", 0]})
    r = graph.read(g, 9)
    assert (r["settings"]["sampler"], r["settings"]["steps"]) == ("heun", 33)


def test_kdx_loaders():
    g = simple(
        **{
            "1": node("KDX_Model_Loader", model_name="q/x-Q8_0.gguf", weight_dtype="default"),
            "70": node(
                "KDX_CLIP_Loader", type="qwen_image", clip_name="enc.gguf", mmproj="m-mmproj.gguf", clip_name_2="none"
            ),
        }
    )
    g["2"]["inputs"]["clip"] = ["70", 0]
    kinds = {f["name"]: f["kind"] for f in graph.read(g, 9, lambda k, n: k == "model" and n.startswith("q/"))["files"]}
    assert kinds == {"style.safetensors": "lora", "q/x-Q8_0.gguf": "model", "enc.gguf": "clip"}


def test_broken_or_empty_workflows():
    for g in ({}, None, {"9": node("KDX_Save_Image", images=["8", 0])}, {"9": {"class_type": "x"}, "a": 5}):
        assert graph.read(g, 9)["missing"]
    loop = simple()
    loop["1"]["inputs"]["model"] = ["2", 0]
    loop["3"]["inputs"]["text"] = ["3", 0]
    assert graph.read(loop, 9)["positive"] is None
