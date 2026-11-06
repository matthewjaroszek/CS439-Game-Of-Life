--Suggest Task Overview-- 
Input: Random init configs of Game of Life 
Output: Identified patterns and frequencies 
Approach: run simulations, segment configurations, cluster patches, compute frequencies 

--Suggested Datasets-- 
Synthetic data from simulations

--References:-- 
https://en.wikipedia.org/wiki/Conway's_Game_of_Life 
https://playgameoflife.com 

--Massive Data--
nohup python3 scripts/run_batch.py --config configs/random_data.yaml >> random.log 2>&1 < /dev/null &