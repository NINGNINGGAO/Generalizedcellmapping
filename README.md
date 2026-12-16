# CELL MAPPING
---------------------------------------------------------------------

## Object

**Global Characteristic Analysis of Dynamic System**

## Theory

**The basic theory is to discretize the state space of the dynamic system into a small geometric body. All cells constitute the cell space. The state transition in the dynamic system naturally corresponds to the transfer between cells. Through the study of the transfer relationship between cells, the study of the original power system is completed.**

## Operation instructions

- Parameter modification in [main.m](CODE/main.m)
- In addition, you need to write your equation into the file.
  - Autonomous Equation [V1_tode.m](CODE/V1_tode.m)
  - Non-autonomous equation [V2_tode.m](CODE/V2_tode.m)
  - Autonomous Equation use GPU [V1_GPU_tode.m](CODE/V1_GPU_tode.m)
  - Non-autonomous equation use GPU [V2_GPU_tode.m](CODE/V2_GPU_tode.m)
- **Qualitative Analysis**
  - Drawing using [NEWplot.m](CODE/NEWplot.m) (Only two-dimensional and three-dimensional drawings)
- **Quantitative Analysis** 
  - Drawing using [GRA.m](CODE/GRA.m) (Only one-dimensional drawings)

## NOTICE

- **Require more than 2017 version!**
