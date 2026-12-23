# Literacy Model

I fit a Lotka–Volterra competition model to US survey data from 1984 to 2025 on reading time and screen time. The goal was to examine how the books and screens compete for children's leisure time

![Model and data over time](over_time.png)

$B(t)$ is reading for fun, in days per week. $M(t)$ is entertainment screen time, in hours per day.

$$\frac{dB}{dt} = r_1 B\left(1 - \frac{B}{K_B}\right) - a_1 BM$$

$$\frac{dM}{dt} = r_2 M\left(1 - \frac{M}{K_M(t)}\right) - a_2 BM$$

Each habit grows toward a ceiling ($K_B$ or $K_M$) and loses ground to the other. Access to screens has grown, so the screen ceiling rises over time:

$$K_M(t) = 4 + \frac{6}{1 + e^{-0.24(t - 28)}}$$

where $t$ is years since 1984.

`scipy.optimize.minimize` finds the four parameters that bring the model closest to the data:

| $r_1$ | $a_1$ | $r_2$ | $a_2$ |
|---|---|---|---|
| 0.259 | 0.024 | 0.802 | 0.050 |


$K_M$ changes over time so there are five Phase plots for different fixed t values and 1 plot for the limit of $K_M$ as t goes to infinity.

![Phase plots from 1984 to 2025, and at the limit](phase_plots.png)

As the screen ceiling rises, the red line moves up and the stable equilibrium slides toward less reading. In 2025 the equilibrium is about 0.4 days of reading per week. At the limit, the equilibrium is about 0.3 days of reading per week.

I found only three screen-time data points, so much of the shape of $M(t)$ comes from the variable ceiling. The 1984 (t=0) value for M was an educated guess. Most of my thought process for the whole project is pasted below. Beyond what's pasted, I also raised $K_B$ from 3 to 3.5 and counted "never or hardly ever" as 0 days.


## Data

- **Reading:** [NAEP Long-Term Trend](https://www.nationsreportcard.gov/ltt/), age 13, "How often do you read for fun on your own time?" I converted the answers to expected days per week using 6 for almost every day, 1.5 for once or twice a week, 0.35 for once or twice a month, 0.05 for a few times a year, and 0 for never or hardly ever.
- **Screens:** Common Sense Census, ages 13 to 18, daily entertainment screen time in 2015 (6:40), [2019 (7:22) and 2021 (8:39)](https://www.commonsensemedia.org/press-releases/two-years-into-the-pandemic-media-use-has-increased-17-among-tweens-and-teens).

## Run it

```
pip install -r requirements.txt
python literacy_model.py
```

## My thought process documented

We are modeling how reading and social media compete for a student’s leisure time and how that affects reading proficiency

Our measure of reading proficiency is NAEP scores.

This will be a system of ODEs that model
How social media engagement and book engagement affect book engagement over time
How social media engagement and book engagement affect social media engagement over time
How social media engagement and book engagement affect reading proficiency over time

Labels:
R(t): reading proficiency; B(t): book engagement; M(t): social media engagement

We need:
dR/dt =
dB/dt = 
dM/dt =

dB/dt and dM/dt are just a Lotka-Volterra model. This situation is like one with two species competing over one food source (ie: rabbits and deer and grass). In this case its books and social media and leisure time


dR/dt is increased by B and decreased by M. We can confidently say dR/dt = fB – gM for some functions f and g, and f and g would include R if we think that B and M have an effect on dR/dt that is proportional to R(t), which seems probable


LOTKA-VOLTERRA
In this case, instead of one species benefiting the other as in a predator-prey model, both species negatively impact the population of the other. We also need a carrying capacity. And growth rates, and coeffs for how strongly one impacts the other. This’ll look like:

dP/dt = rP(1 – P/K) – aPQ

Where P and Q are your species and r is the growth rate of P, K is the carrying capacity of P and a modifies how strongly Q negatively impacts P.

In the context of our problem, the carrying capacity is how much leisure time a student might spend on books or social media. If we want to be accurate, we may have to get tricky with this. A critical part of the real world scenario is that over time access to social media is growing while access to books really isn’t. So the ceiling for social media use has grown over time. This means that we might have to keep K for books constant but make K for social media a function of time.

Two equivalent formulations

Like this. From here we just need to tune our growth rates, our carrying capacities, and our alpha vals.

Having done this, I think we should just forget about dR/dt.

This is because this Lotka-Volterra model is already pretty robust and cool and tells us things like “can social media make reading extinct?” What are the equilibrium points of reading and social media use? Also reading proficiency is hugely a function of leisurely reading so we don’t actually gain much info going from these equations to reading proficiency

The other reason is that I think we should complicate this one step further by tuning our coefficients separately for different socioeconomic / parent-education brackets. It would make it more predictive and comparing the tunings would be cool to show off. I think it could be easy and possible because these NAEP assessments include a lot of this info.
DATA COMPARISON
So here’s the relevant data for B and M
B: time spent reading
NAEP survey responses to the question “How often do you read for fun on your own time?” and the highest level of education attained by either parent
Source: https://www.nationsreportcard.gov/ndecore/xplore/NDE 
This only loosely reflects our choice of model because the data this gives us is percentage of student that read 
Never or hardly ever
Once or twice a month
Once or twice a week
Almost every day

And not how much time each cohort of students spend reading on average.
We can fix this by translating these survey responses into frequency per week
Almost every day: 6 times per week
Once or twice a week: 1.5 times per week
Once or twice a month: 1.5 / 4.33 weeks per month = 0.35 time per week
Never or hardly ever: 3 times a year = 3 / 52 weeks per year  = 0.05 times per week

And then we can take the expected value using these values and the percentages so we have a sort of expected days per week. This is more compatible with the question we are modeling.
M: time spent on social media
	On looking through options, I’ve noticed that reading vals are like “once a week, once a month, etc” but social media vals are more like “x hours a day” or “constantly, many hours a day, etc.” In other words the range of values for time spent reading is broader and less than the range of values for social media, which is a range of mere hours whose min possibly exceeds the highest reading value. This is troubling because a few hour difference in a daily habit probably has negligible impact on a monthly or yearly habit. We might come out with a boring model. An LLM previously pointed out that reading was declining before social media because of tv and such. Accommodating this by expanding M to be screen time might make our model more coherent in this way but also fix the aforementioned problem of M impacting B minimally. It fixes that problem because it means we can expand our tuning data to older data which will have lower screen time values. Thus, our range for M will be expanded and our model can be a little more illustrative. So M becomes
M: time spent on screens
Asking an LLM, looks like there is a Kaiser Family Foundation (KFF)  survey over years 1999 - 2009 for this, and Common Sense Media survey with an almost-same format for 2015 - 2026, all every few years. It reports hours a day of screen use for similar age brackets to NAEP and also has parent education / income data
I had Claude pull these values for B and M and found that these data sets provide too few data points for M to continue with the socioeconomic-split plan. We’ll have to do one tuning. For B we have 13 data points from 1984 - 2025 and for M we have 3 from 2015, 2019, and 2021
Finding the parameters will be similar to prob4 in the SIR Models lab. I think we’ve also done this in the homework several times.
But we need to choose K_B and K_M(t) first. In our model K_B is constant. We need to gauge an upper limit on how much a child might spend reading in a day without any screens. For our 1984 data point, expected reading is 2.68, although in 1992 its 2.75 There was tv all that time, let’s just round up to 3 and neglect the true no-screens situation that ended late 19th century which probably would have higher values.
For K_M(t) we need function that seems reasonable at 1984, and then like 14 hours at infinity. It needs to grow similar to social media access. The KFF data set tells that modern tv time is about 4 hours, so we can use that as a guess for 1984 since there was only tv. For the limit we can reason there are about 24 - 9 waking hours, 7 are at school for half the year so across a year that’s 11.5, and lets drop to 10 for miscellaneous time commitments and extracurriculars.
I searched for some appropriate functions that would slow and level off at a limit and this one seems great: S(t) = start_val + (end_val - start_val) / (1 + exp(steepness * (t - mid_t)))
		= 4 + 6 / (1 + exp(-steepness * (t - 28)))
Steepness needs linear regression on some robust screen access data and that seems too far into the weeds so an LLM did it for me and computed 0.24.
Now we have everything for a parameter best fit 

## Credits

Model and write-up by Aaron Cox. The fitting code is adapted from my own coursework in BYU's Applied and Computational Mathematics program. There's some AI bits in the first half of this readme and I made AI adapt my SIR ODE solver to this problem—which pretty much amounted to swapping the data and equations. It also wrote the plotting code.