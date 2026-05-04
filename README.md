# ML-Final-Project

# Usage

```bash
# Using uv (https://github.com/astral-sh/uv)
uv venv
source .venv/bin/activate
uv pip install pandas scikit-learn matplotlib seaborn
python main.py
```

# Dataset

**Source:** [OCSLAB Dataset Release](https://ocslab.hksecurity.net/Datasets/game-bot-detection)

**Location**: `./aion_dataset/`

## Overview

This dataset contains behavioral features generated from in-game action logs of the MMORPG Aion over an 88-day period (April 9 to July 5, 2010). The data captures 49,739 characters with more than 3 hours of playtime.

The target variable is `Type`, denoting whether a character is a human or a game bot.

## File Descriptions

* **`player_information.csv`**: Basic player stats (playtime, max level, wealth).
* **`player_actions.csv`**: In-game action frequencies (combat, looting, teleporting).
* **`group_activities.csv`**: Multiplayer engagement metrics (party time, guild activity).
* **`social_interaction_diversity.csv`**: Calculated social diversity scores.
* **`network_measures.csv`**: Social graph metrics (node centrality, connection degrees).

> The raw event logs have been processed into five distinct feature sets, but each CSV file can be joined using the `Actor` and `A_Acc` identifier columns.

## Citation
Kang, A. R., Jeong, S. H., Mohaisen, A., & Kim, H. K. (2016). Multimodal game bot detection using user behavioral characteristics. *SpringerPlus*, 5(1), 1-19. DOI: [10.1186/s40064-016-2122-8](https://springerplus.springeropen.com/articles/10.1186/s40064-016-2122-8)
