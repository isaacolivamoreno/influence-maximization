# Ten People, One Message: speaker notes

About 30 to 40 seconds per slide. Press N in the HTML deck to show notes.

## Slide 1: Ten People, One Message
*Presenter 1: The setup* (88 words)

Hi everyone. Our project is called Ten People, One Message. We asked a simple question about spreading news on a social network, and we used two kinds of optimization to answer it. First, we train a model that guesses how strongly two friends are connected. Then, we pick the ten people who should hear a message first so it spreads the farthest. Over the next few minutes, the four of us will walk you through the setup, the training, how we choose ten people, and our main experiment.

## Slide 2: 
*Presenter 1: The setup* (92 words)

Imagine you can tell only ten people about a campus event, and you want the news to keep spreading through their friends. Which ten should you tell first? We call those first ten people the seeds, shown as red dots here, and the task of picking them is called influence maximization. The obvious answer is to pick the most popular people. But if they all know the same crowd, you waste invitations. Sometimes a person from a different circle spreads the message farther. That trade-off is what makes this an optimization problem.

## Slide 3: Data and pipeline
*Presenter 1: The setup* (89 words)

Our data is the public SNAP ego-Facebook dataset. Combined, it has 4,039 people and 88,234 friendships. It is made of ten ego networks. An ego network is one person's friend group plus the friendships among those friends. Each person has anonymized yes or no profile features, like school or employer. Our pipeline has three steps. First, we train a model that learns which pairs look like friends. Second, we turn the model's scores into a forwarding chance on each friendship. Third, we simulate the spread and pick ten seeds.

## Slide 4: One model, nine ways to train it
*Presenter 2: Training* (95 words)

Part one is training. We use one model, logistic regression. It gives each shared profile attribute a weight and turns the total into a score between zero and one. Training means choosing weights that make the loss small, where the loss measures how wrong the predictions are. Picture the loss as the height of a landscape. An optimizer is simply the rule for stepping downhill. We compared nine of them: basic gradient steps, three adaptive methods that tune their own step sizes, L-BFGS which uses curvature, and SPSA which never computes a gradient at all.

## Slide 5: Training results: fast methods nearly tie the best
*Presenter 2: Training* (88 words)

Here is what we found across 990 training runs on ten networks. L-BFGS reached the best average test AUC, 0.714, using 6.70 seconds in total. AUC is the chance that a real friend pair scores higher than a random non-friend pair. AdaGrad, RMSProp, and Adam reached about 0.712 in only 0.26 to 0.29 seconds, roughly 25 times faster. SPSA came last at 0.665. The chart shows the training loss on one network: L-BFGS drops almost straight down in 37 steps, Adam keeps improving slowly, and SPSA barely moves.

## Slide 6: The bridge: from model score to forwarding chance
*Presenter 2: Training* (94 words)

This slide connects part one to part two. For every existing friendship, we take the trained model's score and pass it through the sigmoid function, which squashes any number into a value between zero and one. Then we multiply by 0.1. That gives a forwarding chance, p u v, for that friendship. Pairs that look like strong friends get a chance close to ten percent, and weak ties get a small chance. The 0.1 scale is a simulation assumption. With the L-BFGS model, the average chance was between 5.3 and 6.3 percent across networks.

## Slide 7: Simulating the spread, then choosing ten
*Presenter 3: Choosing ten* (98 words)

Now part two: choosing ten people. To simulate one spread, we flip a weighted coin for every friendship. Each link is open with its forwarding chance. A seed reaches everyone in its connected group of open links. We draw 200 of these scenarios to choose seeds, and 1,000 fresh ones to score them fairly. Then we compare methods. The integer program, solved with Gurobi, finds the exact best ten for the sampled scenarios. Greedy adds one best person at a time, and CELF is a faster version. We also tried a continuous relaxation with gradient methods, and SPSA.

## Slide 8: Greedy nearly matched the exact solver
*Presenter 3: Choosing ten* (93 words)

Here is the headline result for part two. Greedy, using CELF, reached 99.77 percent of the integer program's reach on the scenarios we used to choose the seeds. And it was far faster: about one millisecond per network, compared with about 6.4 seconds for the integer program. When we scored both groups on fresh scenarios, greedy's ten actually did better on eight of the ten networks, because the integer program fits its particular sample. The gradient methods also did well after rounding, while simple rules like picking the highest degree fell well behind.

## Slide 9: Does the training optimizer change the ten names?
*Presenter 4: Key experiment* (92 words)

Now our key experiment. Does the training optimizer change who we pick? We ran greedy five times per network and compared each model's ten names with L-BFGS. Surprisingly, just redrawing the random scenarios, with L-BFGS fixed, left only 3.57 names in common and changed reach by 0.37 percent. Changing the optimizer left 4.92 to 7.60 names in common, with a largest reach difference of 1.41 percent. Using one flat chance on every link reached 0.33 percent fewer people. So the takeaway: different groups of ten reach about the same number of people.

## Slide 10: What we would do at scale, and our limits
*Presenter 4: Key experiment* (95 words)

So what would we recommend for a much bigger network? Train the model with mini-batch Adam, which took about one twenty-fifth of the L-BFGS time with only a 0.19 percent average difference in simulated reach. Then pick seeds with CELF, which got at least 99.15 percent of the best integer program solutions found on the full 4,039-person graph. There are limits. Forwarding is simulated, not observed, because the data has no real sharing records. And our scaling test used only 4,039 people with a fixed one percent chance, so a larger test is still needed.

## Slide 11: Thank you!
*Presenter 4: Key experiment* (79 words)

To wrap up: we trained one model nine ways, turned its scores into forwarding chances, and compared several ways to pick ten seeds. Fast adaptive training methods nearly matched L-BFGS, and greedy nearly matched the exact integer program in a tiny fraction of the time. Most importantly, many different groups of ten reach about the same number of people, so the exact names matter less than we expected. Thank you for watching. We are happy to take any questions.
