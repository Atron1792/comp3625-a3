# Abstract

What the Baldwin effect proposes is that lifetime learning can guide evolution, so behaviour that is first learned gradually becomes the innate behavior. We tested on this on the gridworld. Each genome is 52 weights of a linear Q-function over sensory features, evolved by a GA over 50 generations and population of 50. In the GA plus learning condition, agents update these weights by Q-learning over a 500 step lifetimes, but only the original genome is inherited. A GA-only control starts from the same initial population with learning disabled. We ran across 5 seeds.

Learning changed the course of evolution ([Figure 1](#fig-1)). GA-only populations converged to a median fitness at about zero in every seed, whereas the GA+learning populations escaped this and reached a median lifetime fitness of about +10. Their innate fitness, measured without learning, rose from roughly -13 to a median of about +3. 

To measure the assimilation, we compared greedy actions on 5000 sampled states ([Figure 2b](#fig-3)). Agreement between each generation's innate policy and the end-of-life policy of early learners rose from a chance (0.25) to a median of 0.72 under GA+learning, while GA-only fell to 0.05. The result held on all seeds with the GA+Learning exceeding the GA-only. A weight spaced Cosine similarity ([Figure 2](#fig-2)) was also tested and is left as supplementary as it did detect the effect but disagreed on when it happend, with the effect being detected arounf 20 generations. Cosine similarity is not a failure on this test, it is measuring the same effect in a different way thus left as supplementary material.

The results show or are at least consistent with a Baldwin effect. Learning let evolution escape a state it would not leave alone it could not leave alone, and learned behaviour was assimilated into the genome.

<figure id="fig-1">
  <img src="runs/fig1_fitness.png" alt="Evolutionary fitness comparison between GA-only and GA+learning">
  <figcaption><strong>Figure 1:</strong> Course of evolution comparing GA-only and GA+learning fitness across 50 generations.</figcaption>
</figure>

<figure id="fig-2">
  <img src="runs/fig2_assimilation.png" alt="Cosine Similarity">
  <figcaption><strong>Figure 2:</strong> Weight-space cosine similarity</figcaption>
</figure>

<figure id="fig-3">
  <img src="runs/fig2b_policy_agreement.png" alt="Policy Assimilation">
  <figcaption><strong>Figure 2b:</strong> Greedy action agreement across 5000 sampled states.</figcaption>
</figure>