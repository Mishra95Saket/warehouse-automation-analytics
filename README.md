# Warehouse Automation Analytics

What makes one warehouse robotics installation cost more or take longer than another? This project simulates 250 installations and looks for the answer.

The setup is modeled on GreyOrange's tote-to-person robots, using only what the company publishes on its website. Every number is synthetic, nothing comes from a real site, and the project isn't affiliated with GreyOrange.

## What it found

- **Planning tools saved the most time.** With everything else held equal, projects that used VOS finished about 5 days sooner, and those that used CAD about 2.5 days sooner. Commissioning was also 3 to 4 days shorter.
- **Towers added time.** Each one was linked to about 2.7 extra days.
- **Robot mix affected cost more than schedule.** Sites with mostly horizontal movers cost $3.1M on average, against $3.5M to $3.6M for the rest. They also finished 2 to 3 days sooner, but that gap is small enough to be chance.
- **Region made no real difference.** The averages move around a little, no more than you'd expect at random.

The model behind the duration figures explains about 80% of the variation (R² = 0.80).

These patterns come from rules built into the simulation. They show that the analysis can recover them, not how real installations behave.

## The data

Each row is one installation: region, warehouse size, vertical (VTM) and horizontal (HTM) tote movers, team size, planning tools, towers, servers, stations, cost in millions of dollars, days to install and days to commission.

## Run it

```bash
git clone https://github.com/Mishra95Saket/warehouse-automation-analytics.git
cd warehouse-automation-analytics
pip install -r requirements.txt
python src/generate_robotics_dataset.py --n_projects 250 --seed 42 --output data/robotics_generated.csv
python src/analysis_robotics.py --input data/robotics_generated.csv --output results/summary.xlsx
```

The seed is fixed, so you'll get the same 250 projects and the same results.

## Files

| File | What it does |
| --- | --- |
| `src/generate_robotics_dataset.py` | Creates the simulated installations |
| `src/analysis_robotics.py` | Fits the duration model and compares robot mix, tools and regions |
| `data/robotics_generated.csv` | The 250 installations used above |
| `results/summary.xlsx` | The result tables |
| `results/tools_and_resources.xlsx` | Short notes on the tools and robot types |

## Next steps

- Try models that can pick up interactions, such as random forests
- Simulate phased rollouts and equipment failures
- Put the results in a dashboard
