# AgentBoard with Trajectory-Based Skill Memory

This repository extends **AgentBoard** with trajectory-based reusable skill memory for **ALFWorld**.

The project was developed in two stages:

- **V1:** trajectory-based skill extraction, failure reflection, ADD / MODIFY / KEEP updates, state-aware invocation, and validation-before-activation.
- **V2:** structured preconditions, trajectory grounding, self-validating repair, runtime state reconstruction, parameter grounding, and constrained execution for uniquely resolvable actions.

---

## Overview

### V1

V1 adds persistent cross-task micro-skills on top of AgentBoard's `VanillaAgent`.

~~~text
Past trajectories
      |
      +--> successful evidence --> skill extraction
      |
      +--> failed trajectory --> failure reflection
                                |
                                v
                          skill candidate
                                |
                                v
                       ADD / MODIFY / KEEP
                                |
                                v
                       candidate library
                                |
                                v
                      state-aware invocation
                                |
                                v
                         validation gate
                         /             \
                     ACCEPT           REJECT
                       |                |
                active library     keep old library
~~~

V1 showed that persistent skills can improve local progress and action grounding, but free-text skill conditions and soft prompt-level guidance were not sufficient for reliable long-horizon execution.

### V2

V2 extends the system into **trajectory-grounded structured skill memory**.

~~~text
Trajectory
   |
   +--> success --> grounded skill extraction
   |
   +--> failure --> grounded failure reflection
                          |
                          v
                  candidate micro-skill
                          |
                          v
               state consistency check
                          +
                action grounding check
                          |
                    invalid?
                  /          \
                yes           no
                 |             |
                 v             |
            bounded repair     |
                 |             |
                 +-------------+
                          |
                          v
                ADD / MODIFY / KEEP
                          |
                          v
                 candidate library
                          |
                          v
                validation before
                    activation
                          |
                          v
                runtime state-aware
                     retrieval
                          |
                          v
                parameter grounding
                          |
                          v
              constrained execution
              when action is uniquely
                    resolvable
~~~

The central V2 observation is:

> **Retrieving the correct skill does not guarantee correct execution.**

A reusable skill must also have state preconditions grounded in trajectory evidence and, when possible, be grounded to concrete executable actions at runtime.

---

## Main V2 Components

### 1. Structured Skill Preconditions

V2 skills can contain machine-checkable `state_requirements`.

Example:

~~~json
{
  "name": "clean_target_with_sinkbasin",
  "condition": "the target object is in inventory and the agent is currently at a sinkbasin",
  "state_requirements": {
    "target_in_inventory": true,
    "at_sinkbasin": true
  },
  "instruction": "clean <target> with <sinkbasin>"
}
~~~

Structured state is used as the source of truth for runtime compatibility checks.

### 2. Trajectory-Grounded Extraction

LLM-generated preconditions are not trusted directly.

For successful trajectories, V2 reconstructs the state immediately before a successful action and compares it with the proposed requirements.

For example, an LLM-proposed cleaning skill initially claimed:

~~~text
target_visible = true
at_sinkbasin = true
~~~

Trajectory evidence showed that the target was already held and was no longer visible in the environment.

The grounded state became:

~~~text
target_in_inventory = true
at_sinkbasin = true
~~~

The natural-language condition is then regenerated from the corrected structured state.

### 3. Grounded Failure Reflection

Failed trajectories are handled separately from successful demonstrations.

Deterministic signals include:

- whether the target was observed;
- whether the target was picked up;
- whether irrelevant objects were picked up;
- repeated failed or help-query actions;
- whether task progress was made.

These signals are used to reconcile LLM-proposed failure-derived skill conditions.

### 4. Instruction Consistency

The first executable action of a skill must be compatible with the current structured state.

Example:

~~~text
state:
target_visible = false

instruction:
take <target>
~~~

This is inconsistent because `take` requires a visible target.

### 5. Action Grounding

Generated instructions are checked for known unsupported pseudo-actions such as:

~~~text
search ...
find ...
look for ...
inspect ...
~~~

This was motivated by an early learned skill that generated the invalid ALFWorld action:

~~~text
search countertop 1
~~~

### 6. Validation-Guided Bounded Repair

If a candidate fails state-consistency or action-grounding checks, V2 performs bounded repair.

The grounded structured state is preserved while the instruction is repaired and revalidated.

### 7. Unified Trajectory Skill Learner

`trajectory_skill_learner.py` unifies both learning paths:

~~~text
trajectory
   |
   +--> success --> grounded extraction
   |
   +--> failure --> self-validating failure pipeline
                          |
                          v
                       candidate
                          |
                          v
                 ADD / MODIFY / KEEP
~~~

Candidate libraries are created separately from the active library.

LLM-generated `MODIFY` results are also revalidated before use.

### 8. Runtime State Reconstruction

`SkillAgent` reconstructs lightweight runtime state from episode memory.

Tracked information includes:

- target in inventory;
- target visibility;
- current location;
- whether the agent is at a sinkbasin;
- whether the current container is closed;
- whether the held target has already been cleaned.

Helper observations such as `check valid actions` and `inventory` do not overwrite the latest meaningful world observation.

`Nothing happens` is also treated as state-neutral so that known world state is not erased after a failed action.

### 9. Parameter Grounding and Constrained Execution

Abstract skill parameters are grounded to concrete environment entities.

For example:

~~~text
go to <sinkbasin>
~~~

can become:

~~~text
go to sinkbasin 1
~~~

When a retrieved skill resolves to one unambiguous executable action, V2 can execute it directly rather than asking the LLM to reinterpret the skill.

The current implementation uses this conservatively for actions such as:

~~~text
go to sinkbasin 1
clean plate 1 with sinkbasin 1
~~~

Other task decisions remain under normal LLM control.

---

## V1 Evaluation

The original V1 held-out set contained:

~~~text
10, 17, 20, 23, 78
~~~

| Metric | VanillaAgent | V1 SkillAgent |
|---|---:|---:|
| Success Rate | 0.000 | 0.000 |
| Average Progress Rate | 0.250 | 0.300 |
| Grounding Accuracy | 0.780 | 0.833 |

V1 improved progress and grounding but did not improve full-task success.

---

## V2 Frozen Regression Evaluation

The V2 regression set was frozen as:

~~~text
91, 92, 18, 76, 107
~~~

These examples were observed during V2 development, so the results should be interpreted as **regression evidence rather than an unbiased fresh held-out generalization result**.

### Aggregate Results

| Metric | V1 Library + State-Gate Control | Final V2 |
|---|---:|---:|
| Success Rate | 0.20 | **0.80** |
| Average Progress Rate | 0.65 | **0.85** |
| Grounding Accuracy | 0.7568 | **0.8956** |

### Final V2 Per-Example Results

| Example | Success | Progress Rate | Grounding Accuracy | Steps |
|---|---:|---:|---:|---:|
| 91 | 1 | 1.00 | 0.9444 | 17 |
| 92 | 1 | 1.00 | 1.0000 | 14 |
| 18 | 1 | 1.00 | 1.0000 | 9 |
| 76 | 0 | 0.25 | 0.5333 | 29 |
| 107 | 1 | 1.00 | 1.0000 | 7 |
| **Average** | **0.80** | **0.85** | **0.8956** | — |

Four of the five frozen regression examples reached full success.

Example 76 remains unresolved.

---

## Failure Analysis: Repeated Cleaning Loop

During development, Example 18 exposed an important runtime-state bug.

After deterministic cleaning was introduced, the agent successfully reached:

~~~text
Progress Rate = 0.75
Grounding Accuracy = 1.0
~~~

but repeatedly executed:

~~~text
clean soapbar 1 with sinkbasin 2
~~~

until the step limit.

The action itself was correct. The runtime state simply did not remember that the target had already been cleaned.

After cleaned-target tracking was added, the trajectory became:

~~~text
pick target
 go to sink
 clean target
 mark target as cleaned
 return control to LLM
 navigate to destination
 put target
~~~

Example 18 then completed in **9 steps** with:

~~~text
Success Rate = 1.0
Progress Rate = 1.0
Grounding Accuracy = 1.0
~~~

This demonstrates that reusable skills require explicit state-transition tracking in addition to retrieval.

---

## Reproduce V1

Run the VanillaAgent baseline:

~~~bash
python agentboard/eval_main.py \
  --cfg-path eval_configs/main_results_alfworld_final_baseline.yaml \
  --tasks alfworld \
  --model gpt-4o-mini
~~~

Run V1 SkillAgent:

~~~bash
python agentboard/eval_main.py \
  --cfg-path eval_configs/main_results_alfworld_final_skill.yaml \
  --tasks alfworld \
  --model gpt-4o-mini
~~~

The V1 held-out example IDs are:

~~~text
10, 17, 20, 23, 78
~~~

---

## Reproduce V2 Regression Runs

Final V2 skill library:

~~~text
skills/alfworld_skills_v2.json
~~~

Release configs:

~~~text
eval_configs/main_results_alfworld_v2_release_ex91.yaml
eval_configs/main_results_alfworld_v2_release_ex92.yaml
eval_configs/main_results_alfworld_v2_release_ex18.yaml
eval_configs/main_results_alfworld_v2_release_ex76.yaml
eval_configs/main_results_alfworld_v2_release_ex107.yaml
~~~

Run all five:

~~~bash
for ex in 91 92 18 76 107; do
  python agentboard/eval_main.py \
    --cfg-path eval_configs/main_results_alfworld_v2_release_ex${ex}.yaml \
    --tasks alfworld \
    --model gpt-4o-mini
done
~~~

A general V2 config is also provided:

~~~text
eval_configs/main_results_alfworld_final_skill_v2.yaml
~~~

---

## Main Added Files

~~~text
agentboard/
 agents/
   └── skill_agent.py

 skill_learning/
    ├── micro_skill_extractor.py
    ├── failure_reflector.py
    ├── failure_skill_pipeline.py
    ├── instruction_consistency.py
    ├── instruction_grounding.py
    ├── repair_workflow.py
    ├── skill_normalization.py
    ├── skill_repair.py
    ├── skill_state.py
    ├── state_grounding.py
    ├── trajectory_skill_learner.py
    ├── trajectory_state.py
    └── validation_gate.py

skills/
 alfworld_skills.json
 alfworld_skills_v2.json
~~~

---

## Current Limitations

The current implementation remains a research prototype.

Important limitations include:

- evaluation focuses on a small number of `pick_clean_then_place` ALFWorld tasks;
- the V2 regression set is not a fresh unbiased held-out benchmark;
- Example 76 remains unsolved;
- constrained execution covers only a small set of uniquely groundable actions;
- destination navigation and final placement are still largely handled by the base LLM;
- not every useful ALFWorld state predicate is represented in the shared structured schema;
- generic semantic skill selection may require an additional LLM call;
- broader task families and larger-scale evaluation remain future work.

The results demonstrate a working trajectory-grounded skill-memory architecture, not complete ALFWorld mastery.

---

## Project Summary

V1 showed that persistent micro-skills can improve local progress and grounding.

V2 showed that robust skill reuse additionally requires:

~~~text
trajectory-grounded preconditions
 instruction validation
 bounded repair
 runtime state tracking
 parameter grounding
 constrained execution when the next action is unambiguous
~~~

The final V2 prototype improves success, progress, and grounding on the frozen regression set while preserving validation-before-activation for learned persistent memory.

---

## What's New
- **[2024.01.15]** 📣 AgentBoard is released.
- **[2024.03.11]** 🥳 AgentBoard is accepted by LLMAgents @ ICLR 2024

## Introduction

AgentBoard emphasizes **analytical evaluation** for Large Language Models (LLMs) as generalist agents to perceive and act within various environments. It outlines four principles for constructing a benchmark to evaluate LLMs as generalist agents:
 1. **Task Diversity**: AgentBoard incorporates 9 distinct tasks to comprehensively understand the generalist ability of LLM agents, which is built upon LLM's extensive knowledge base and exceptional scenario comprehension.
 2. **Multi-round Intercation**: AgentBoard provides multi-round interaction between agents and environment, which is necessary to reflect the evolutionary nature of human intelligence, which continuously receives information and adapts towards the environment.
 3. **Partially-Observable Environments**: In AgentBoard, the complete state of the environment is not available to the agent, which assesses agent world modeling ability as additional knowledge needs to be acquired through online
exploration.
 4. **Analytical Evaluation**: AgentBoard is a systematic evaluation platform: it includes a user-friendly script to construct goal-oriented reflex agents for a range of models, and features a panel for visualizing and interpreting results across multiple dimensions of agent proficiency, including *fine-grained progress rates, grounding accuracy, performance breakdown for hard and easy examples, long-range in- teractions, detailed performance across various sub-skills, and trajectory with friendly visualization*

<div align="center">

<img src="./assets/main_graph.png">
<!-- <h1> A nice pic from our website </h1> -->

</div>



## Table of Contents
<details>
<summary>
Click to expand the table of contents
</summary>

- [What's New](#whats-new)
- [Introduction](#introduction)
- [🚀 Quick Start](#-quick-start)
  - [Setup Environment](#setup-environment)
  - [Evaluate Models](#evaluate-models)
  - [Launch AgentBoard Analytical Evaluation Panel](#launch-agentboard-analytical-evaluation-panel)
- [Data](#data)
  - [Data Overview](#data-overview)
  - [Download Link](#download-link)
- [Evaluation Details](#evaluation-details)
  - [Evaluation Preparation](#evaluation-preparation)
    - [Internet Access](#internet-access)
    - [Environment Preparation](#environment-preparation)
  - [Running Proprietary Models](#running-proprietary-models)
    - [For Tasks except WebShop](#for-tasks-except-webshop)
    - [For WebShop](#for-webshop)
  - [Running Open-source Models](#running-open-source-models)
  - [LLM Customization](#llm-customization)
  - [Agent Customization](#agent-customization)
  - [Runtime Estimation](#runtime-estimation)
- [️Citation](#️citation)
- [License](#license)
</details>


## 🚀 Quick Start 

Here we provide a quick start guide to evaluate LLM agents on AgentBoard within 30 minutes. 

### Setup Environment
We provide both local setup (recommended) and docker as follows:
<details>
<summary>
Click to expand local setup procedures (~ 15 minutes).
</summary>

Setup with a setup.sh: 

**Step 1. Create a conda environment**
```shell
conda create -n ${YOUR_ENV_NAME} python=3.8.13  # python version should be 3.8.13
conda activate ${YOUR_ENV_NAME}
```

**Step 2. Git clone this repo**
```shell
git clone https://github.com/hkust-nlp/AgentBoard.git
```

**Step 3. Download the data from huggingface**
```shell
# Download the data and move it to the project root dir
cd AgentBoard
mkdir data
wget https://huggingface.co/datasets/hkust-nlp/agentboard/resolve/main/data.tar.gz
tar -zxvf data.tar.gz
```

**Step 4. Set up the environment for tasks except WebArena**
```shell
INSTALL_WEBARENA=false bash ./setup.sh

# After running the above command, the env will support other tasks than WebArena
```

**Step 5. Set up the environment for WebArena**
```shell
# Please check whether the dubs and Xvfb are installed before building it
# For Ubuntu or Debian
dpkg -l | grep dbus  # will return the info
systemctl status dbus  # will return the status(active (running))
dpkg -l | grep xvfb  # will return the info

#-----------------------------------------------------------------------#

# For CentOS
yum list installed | grep Xvfb  # will return the Xvfb info
systemctl status dbus  # will return the status(active (running))
dnf list installed | grep dbus  # will return the dbus info
```

If so, you may install the webarena environment directly.
```shell
INSTALL_WEBARENA=true bash ./setup.sh
```

If not, please jump to Step 6 or [Installation by Docker](#52-installation-by-docker)

**(Additional) Step 6. Install the dubs and Xvfb**
```shell
# You must use the sudo permission to do the following:

# For Ubuntu or Debian
# Install and start the dbus service
apt-get install dbus
/etc/init.d/dbus start

# Install ans start the Xvfb
sudo apt-get update
sudo apt-get install xvfb

INSTALL_WEBARENA=true bash ./setup.sh
#--------------------------------------------------------#

# For Centos
# Install and start the dbus service
yum install -y dbus-x11
/etc/init.d/dbus start

# Install ans start the Xvfb
yum update
yum install -y Xvfb

INSTALL_WEBARENA=true bash ./setup.sh
```
</details>

<details>
  <summary>
Click to expand docker setup procedures. (~12G, 5 minutes)
</summary>

  Docker info: CentOS

**Step 1. Pull the docker image and run docker locally**
```shell
docker pull zzh202121/agentboard:0117
docker run -itd \
    --gpus all \
    --network host \
    --name agent_space \
    --shm-size 64gb \
    -v /MODEL_PATH:/model_download \
    -v /DATA_PATH:/data \
    zzh202121/agentboard:0117 \
    /bin/bash
docker attach agent_space # YOUR_CONTAINER_NAME
```

**Step 2. activate the env**
```shell
conda activate agentboard
```

**Step 3. Download the code and data**
```shell
git clone https://github.com/hkust-nlp/AgentBoard.git  # clone repo
# Download the data and move it to the project root dir
cd AgentBoard
mkdir data
wget https://huggingface.co/datasets/hkust-nlp/agentboard/resolve/main/data.tar.gz
tar -zxvf data.tar.gz
```

**Step 3. Build search engine index(For WebShop)**
```shell
cd ./agentboard/environment/WebShop/search_engine
mkdir -p resources resources_100 resources_1k resources_100k
python convert_product_file_format.py # convert items.json => required doc format
mkdir -p indexes
./run_indexing.sh
cd ../../../
```

**Step 4. Start web service(For Webarena)**
```shell
/etc/init.d/dbus start  # start dbus
Xvfb :99 -screen 0 1280x720x24 &  # start xvfb display
export DISPLAY=:99
python -m playwright install
```
</details>

### Setup Environment Variables in `AgentBoard/.env`
Environment Variables needed for AgentBoard include:
```
PROJECT_PATH = {path to project}/AgentBoard

ANTHROPIC_API_KEY=...
OPENAI_API_KEY=...

TODO_KEY=...
MOVIE_KEY=...
SHEET_EMAIL=...

WANDB_API_KEY=...
```
<details>
<summary>
Click to expand API key setup procedures.
</summary>

**Variables 1: API keys for Tool tasks**

Since API keys for **Tool** tasks are private, we do not provide them in this repo.

Please follow this detailed [guide](./assets/api_keys_tool.md) to get API keys for **Tool** tasks.

**Variables 2: Weights&Bias key for AgentBoard Online Visualization**

Please paste `WANDB_API_KEY` from here [guide](https://wandb.ai/authorize) in `.env` file to login Weights&Bias for AgentBoard Visulization.


**Variables 3: API keys for Proprietary models**

**⚠️ You don't need to setup API keys for models you don't want to use.**

If you use OpenAI models, please put your API keys in `.env` file.
```shell
OPENAI_API_TYPE="open_ai"
OPENAI_API_KEY=${YOUR_OPENAI_API_KEY}
```

If you use Anthropic models, please put your API keys in `.env` file.
```shell
ANTHROPIC_API_KEY=${YOUR_ANTHROPIC_API_KEY}
```
</details>

### Evaluate Models
Example script for `GPT-3.5-Turbo`:
```
python agentboard/eval_main.py \
    --cfg-path eval_configs/main_results_all_tasks.yaml \
    --tasks alfworld \
    --model gpt-3.5-turbo-0613 \
    --wandb \
    --log_path ./results/gpt-3.5-turbo-0613 \
    --project_name evaluate-gpt-35-turbo-0613 \
    --baseline_dir ./data/baseline_results
```
We now offer configuration for 12 SOTA LLM models (`gpt-4`,`gpt-3.5-turbo-0613`, `text-davinci-003`,`claude2`,`deepseek-67b`,`lemur-70b`, `mistral-7b`,`codellama-13b(34b)`,`llama2-13b(70b)`,`vicuna-13b-16k`) and a simple reflex agent based on act-only prompting. You could also customize your own [agents](https://github.com/hkust-nlp/AgentBoard/blob/main/assets/agent_customization.md) and [LLMs](https://github.com/hkust-nlp/AgentBoard/blob/main/assets/llm_customization.md). Models supported by [vLLM](https://github.com/vllm-project/vllm) should be generally supported in AgentBoard, while different models may require specific prompt templates.


### Launch AgentBoard Analytical Evaluation Panel
AgentBoard integrates illustrative [Weights&Bias](https://wandb.ai/site) visualization to help researchers better systematically analyze LLM agents. You can simply turn on `--wandb` switch in the arguments and customize the `project_name` and `baseline_dir` of your wandb project as the evaluation command above.

Before running, you need to setup wandb login or environment variable as instructed in [quick-start](#setup-environment-variables-in-agentboardenv). The visualization results would be both stored offline at `\wandb`. Normally after executing the evaluation command, you can visualize the live AgentBoard panel online at `https://wandb.ai/{your_wandb_id}/{project_name}`. We provide example WandB logging pages for [GPT-4](https://wandb.ai/agentboard/llm-agent-eval-gpt-4-all), [GPT-3.5-Turbo](https://wandb.ai/agentboard/llm-agent-eval-gpt-35-turbo-all), and [DeepSeek-67b](https://wandb.ai/agentboard/llm-agent-eval-deepseek-67b-all).

Note that if your run is not logged online (on a cluster without internet), you could later sync local runs to wandb online with `wandb sync [OPTIONS] [PATH]..` as detailed in [wandb docs](https://docs.wandb.ai/ref/cli/wandb-sync). For more information about the features of the AgentBoard panel, Please kindly check this [Blog](https://wandb.ai/agentboard/llm-agent-eval-gpt-35-turbo-all/reports/Using-Wandb-to-Launch-AgentBoard--Vmlldzo2MTg1Njc4) for more information.


#### Local log files
In addition to online results viewing, local logs are automatically stored in `{log_path}`. In WebArena, we additionally support more detailed trajectory files, including web page screenshots and network traffic records.
<details>
  <summary>
    Log file organization: 
  </summary>

```
{log_path}
├── logs                    # detailed example-wise logs for each task
│  ├── webarena_tracks      # WebArena provided rendered HTML files of the execution trace and a './trace' folder which is automatically generated with Playwright
│  │  ├── traces
│  │  │  ├── 102.zip
│  │  ├── render_102.html
│  │  ├── ...
│  ├── alfworld.jsonl       # each line is a json dictionary logging the statistics, trajectory, and prompt for each example
│  ├── babyai.jsonl
│  ├── ...
├── all_results.txt         # overall metrics for each task
├── dimension.txt           # agent capability dimensional scores for current LLM agent
├── alfworld.txt            # a general log for example-wise statisitcs for each task
├── babyai.txt              
└── ...              
```
</details>


## Data

### Data Overview
AgentBoard is composed of 9 diverse tasks which can be divided into 4 types, including **Embodied AI**, **Game**, **Web**, and **Tool**:



<table align="center">
  <tbody>
    <tr align="center" valign="bottom">
      <td>
        <b>Embodied AI</b>
      </td>
      <td>
        <b>Game</b>
      </td>
      <td>
        <b>Web</b>
      </td>
      <td>
        <b>Tool</b>
      </td>
    </tr>
    <tr valign="top">
<td>

- AlfWorld
- ScienceWorld
- BabyAI

</td>

<td>

- Jericho
- PDDL

</td>

<td>

- WebShop
- WebArena

</td>

<td>

- Tool-Query
- Tool-Operation

</td>

  </tr>
  </tbody>
</table>


To help researchers quickly understand evaluation data of each task, we provide **Dataset Viewer** at Huggingface Dataset: [🤗 AgentBoard](https://huggingface.co/datasets/hkust-nlp/agentboard).

> Note: Please download the dataset from the link provided below for the reason that the data in Dataset Viewer is not complete.

### Download Link
You can download the whole evaluation data by running the following command:
```shell
wget https://huggingface.co/datasets/hkust-nlp/agentboard/resolve/main/data.tar.gz
```
Please uncommpress the file and move the data to `AgentBoard/data`.
```shell
cd AgentBoard
mkdir data
tar -zxvf data.tar.gz
```

The file structure of evaluation data is as follows:
<details>
<summary>
Click to expand the file structure
</summary>

```
data
├── baseline_results
├── alfworld
│   ├── alfred.pddl # additional data for alfworld
│   ├── alfred.twl2 # additional data for alfworld
│   ├── json_2.1.1  # additional data for alfworld
│   └── test.jsonl
├── babyai
│   └── test.jsonl
├── jericho
│   ├── test.jsonl
│   └── z-machine-games-master  # additional data for jericho
├── pddl
│   └── test.jsonl
├── scienceworld
│   └── test.jsonl
├── tool-operation
│   └── test.jsonl
├── tool-query
│   ├── academia  # additional data for academia tool
│   └── test.jsonl
├── webarena
│   └── test.jsonl
└── webshop
    └── test.jsonl
```

**We also provide baseline run loggings in `data/baseline_results`, which can be used for visualization in our panel. **

</details>


## Evaluation Details
### Evaluation Preparation

#### Internet Access
For regions with Internet restrictions, to evaluate the **Tool-Query**, **Tool-Operation** and **WebArena** tasks, please make sure that the machine can access the Internet.

You can check whether you have network issues by observing the output during the execution process.

#### Environment Preparation
We provide two ways to install the environment of AgentBoard, as specified in [QuickStart](#setup-environment).


### Running Proprietary Models
In this section, we provide a script to evaluate the closed-source models on each task.

Please do not forget to set the environment variables (e.g., `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`) before running the following commands.

#### For Tasks except WebShop
We provide a quick start script to evaluate the `gpt-3.5-turbo-0613` model on `alfworld` task.

```shell
python agentboard/eval_main.py \
    --cfg-path eval_configs/main_results_all_tasks.yaml \
    --tasks alfworld \
    --model gpt-3.5-turbo-0613 \
    --wandb \
    --log_path ./results/gpt-3.5-turbo-0613 \
    --project_name evaluate-gpt-35-turbo-0613 \
    --baseline_dir ./data/baseline_results
```
Parameters:
- `--cfg-path`: The path of the config file, please refer to `eval_configs/main_results_all_tasks.yaml` for more details.
- `--tasks`: The tasks to be evaluated, e.g. `tool-query`, `tool-operation`, `webarena`, `alfworld`, `babyai`, `jericho`, `pddl`, `scienceworld`.
- `--model`: The LLM to be evaluated. We provide some LLM models, including:
  - `gpt-3.5-turbo`
  - `gpt-3.5-turbo-16k`
  - `gpt-4`
  - `text-davinci-003`
  - `claude2`
- `wandb`: Online visualization will be launched given this parameter. Remove this parameter from the script if you don't need visualization, e.g. during debugging.
- `log_path`: Path to save logs, as specified [here](#check-and-analyze-results).
- `project_name`: Project name for Weights&Bias. This parameter is not necessary when wandb parameter is not used.
- `baseline_dir`: Directory to results files of baseline models you want to compare with during the run.

#### For WebShop

First, please start the WebShop server by running the following commands:
```shell
cd ./agentboard/environment/WebShop
bash ./run_dev.sh
cd ../../..
```

Then, run the following command to evaluate the `gpt-3.5-turbo-0613` model on `webshop` task.
```shell
python agentboard/eval_main.py \
    --cfg-path eval_configs/main_results_all_tasks.yaml \
    --tasks webshop \
    --model gpt-3.5-turbo-0613 \
    --wandb \
    --log_path ./results/gpt-3.5-turbo-0613 \
    --project_name evaluate-gpt-35-turbo-0613 \
    --baseline_dir ./data/baseline_results
```

### Running Open-source Models
In AgentBoard, we have pre-supported the following 8 open-source models, by default we use `vLLM` to speed up inference.
  - `llama2-13b`
  - `llama2-34b`
  - `codellama-13b`
  - `codellama-34b`
  - `vicuna-13b-16k`
  - `lemur-70b`
  - `deepseek-67b`
  - `mistral-7b`

> Please refer to `eval_configs/main_results_all_tasks.yaml` for more details about these models.


To evaluate these models, you can run the following command:
```shell
python agentboard/eval_main.py \
    --cfg-path eval_configs/main_results_all_tasks.yaml \
    --tasks ${TASK_NAME} \
    --model ${OPEN_SOURCE_MODEL_NAME}
```
We also provide LLM customizations, please refer to [LLM Customization](#llm-customization) for more details.


### LLM Customization

Please refer to [llm_customization.md](./assets/llm_customization.md) for more details about LLM customization.


### Agent Customization

Please refer to [agent_customization.md](./assets/agent_customization.md) for more details about agent customization.


### Runtime Estimation

The evaluation runtime for a language model depends on the device/API, model, and inference architecture used. In the case of open-source LLMs, the vllm inference speed is approximately 10 times faster than the huggingface pipeline.

To estimate the total time needed for evaluation, you can run a few steps to measure the inference speed and multiply it by the total number of LLM inferences, which is within 15,000 rounds.

The general formula for estimating the total time is `4h * speed`. Here are some examples of our runtime:

|     Model     | Device/API | Inference Architecture | Inference Speed | Total-time |
|:-------------:|:----------:|:----------------------:|:---------------:|:----------:|
|      GPT4     |  azure API |            -           |    1.5s/round   |    5.5h    |
| GPT-3.5-Turbo |  azure API |            -           |     1s/round    |     3h     |
| DeepSpeed-67b |   8*V100   |          vllm          |     5s/round    |    18.5h   |
|   Llama2-70b  |   8*V100   |          vllm          |     8s/round    |     28h    |
|   Llama2-70b  |   4*A100   |          vllm          |     4s/round    |   13.5h    |

## ️Citation
If you find this repository useful, please consider giving star and citing our paper:
```
@misc{ma2024agentboard,
      title={AgentBoard: An Analytical Evaluation Board of Multi-turn LLM Agents}, 
      author={Chang Ma and Junlei Zhang and Zhihao Zhu and Cheng Yang and Yujiu Yang and Yaohui Jin and Zhenzhong Lan and Lingpeng Kong and Junxian He},
      year={2024},
      eprint={2401.13178},
      archivePrefix={arXiv},
      primaryClass={cs.CL}
}

```

## License
[![Apache-2.0 license](https://img.shields.io/badge/Code%20License-Apache--2.0-blue.svg)](https://www.apache.org/licenses/LICENSE-2.0)

The AgentBoard codebase is licensed under a [Apache-2.0 License](https://www.apache.org/licenses/LICENSE-2.0).

[![GPL-2.0](https://img.shields.io/badge/Data%20License-GPL--2.0-blue.svg)](https://www.gnu.org/licenses/old-licenses/gpl-2.0.html)

The AgentBoard dataset is licensed under a
[GNU General Public License, version 2](https://www.gnu.org/licenses/old-licenses/gpl-2.0.html).

<!-- 
## 10. Acknowledgements
- Alfworld, ScienceWorld...
- We would like to express our gratitude to [Open-Meteo](https://open-meteo.com/), [The Movie Database](https://www.themoviedb.org/), [Aminer](https://www.aminer.org/citation), [Todoist](https://todoist.com/) and [Google Sheets](https://www.google.com/sheets/about/) for making their APIs or data available. -->
