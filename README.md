# Population-Based-Algorithms

## Note

- We are building off of the Neural Network Project ALOT for this 
- The first commit was copying all info over and checking to make sure the nums are the same
- Numbers are the same so we can now being on step 3
- Parts 6-8 done: `src/differential_evolution.py`, `src/particle_swarm.py`, `src/tune_population.py`
  - Checks: `python src/test_part6_7.py` (run from the project folder)
  - Tuned GA/DE/PSO settings are in `tuning_results_p4/` (30 random configs per method per dataset)
  - Re-run tuning: `OMP_NUM_THREADS=1 python src/tune_population.py` (single-threaded numpy is much faster here)

## 1. Setup & Planning

- Reuse the shared Project 3 repo (branch or new folder for P4)?
- Pull the "best" feedforward architecture for each of the 6 datasets from Project 3 and save them in one config file
  - Hidden layers, nodes per layer, activation functions
- Confirm the 5×2 CV fold seeds/splits from Project 3 are saved
  - If the folds are identical, you can reuse the P3 backprop results
- Agree on a common trainer interface
  - e.g., every method implements `train(network, X_train, y_train) -> weights` and logs a convergence history
- Agree on a shared "budget" unit for fair comparison
  - e.g., number of fitness evaluations or forward passes, so convergence rates are comparable across algorithms
- Decide the task split between the two of you
  - e.g., one person does GA + DE, the other does PSO + harness/plots

## 2. Data & Network Carry-Over (verify before building anything new)

- Confirm all 6 preprocessed datasets load exactly as in P3
  - Missing values handled, categorical encoding, normalization, Forest Fires log-transform, etc.
- Confirm the feedforward network forward pass from P3 still works on each dataset
- Re-run backprop on one dataset/fold and confirm it matches the P3 numbers
  - Sanity check that nothing broke

## 3. Core Building Blocks

- Flatten network weights + biases into a single real-valued vector
  - This is the chromosome (GA), agent (DE), or particle (PSO)
- Unflatten a vector back into layer weight matrices
- Fitness function: forward pass on the training set → loss
  - Regression: MSE
  - Classification: cross-entropy or classification error (cross-entropy is smoother and usually easier to optimize)
- Evaluation metrics (same as P3)
  - Classification error/accuracy
  - MSE (and any others you reported before)
- Weight initialization range for populations
  - e.g., uniform in [-1, 1] or Xavier-scaled
- Convergence logger
  - Record best and mean population fitness per generation/iteration
  - Record train loss per epoch for backprop
- Optional speedup: vectorize fitness evaluation so the whole population is evaluated in one batched forward pass

## 4. Backpropagation (from Project 3)

- Wrap the existing backprop code in the shared trainer interface
- Add convergence logging (loss vs. epoch, converted to the shared budget unit)
- Keep the tuned P3 hyperparameters (learning rate, momentum, batch size)
  - Re-tune only if the folds changed

## 5. Genetic Algorithm (real-valued chromosomes)

- Initialize a population of weight vectors
- Selection
  - e.g., tournament selection with tournament size k
- Crossover for real values, applied with crossover rate
  - e.g., arithmetic/blend crossover or uniform crossover
- Mutation
  - e.g., Gaussian noise added per gene, using mutation rate and mutation step size σ
- Replacement strategy
  - Generational with elitism, or steady-state
- Termination condition
  - Max generations / budget, or no improvement for N generations
- Test on one small dataset first (e.g., Congressional Vote or Breast Cancer) and confirm loss decreases

## 6. Differential Evolution

- Initialize the population of weight vectors
- Mutation (DE/rand/1)
  - For each target vector, build a donor from three distinct random vectors using scaling factor F
- Binomial crossover with crossover probability CR
  - Force at least one gene to come from the donor
- Greedy selection
  - Trial vector replaces the target only if its fitness is better or equal
- Termination condition (same budget as the other methods)
- Test on one small dataset first and confirm loss decreases

## 7. Particle Swarm Optimization

- Initialize particle positions (weight vectors) and velocities
- Track personal best (pbest) per particle and global best (gbest)
- Velocity update
  - Inertia ω, cognitive coefficient c1, social coefficient c2
  - Random r1, r2 each update
- Velocity clamping (and/or position bounds) to prevent explosion
- Position update, then refresh pbest/gbest
- Termination condition (same budget as the other methods)
- Test on one small dataset first and confirm loss decreases

## 8. Hyperparameter Tuning Infrastructure

- Reuse the tuning procedure from prior projects (same held-out tuning split / inner validation)
- Parameters to tune
  - **Backprop:** learning rate, momentum, batch size (or reuse P3 values)
  - **GA:** population size, crossover rate, mutation rate (plus mutation σ, tournament size)
  - **DE:** population size, scaling factor F, crossover probability CR
  - **PSO:** swarm size, inertia ω, cognitive c1, social c2
- Use a fixed evaluation budget during tuning so settings are compared fairly
- Tune per dataset (or justify sharing settings across datasets)
- Save tuning results to file
- Document the tuning methodology clearly (for the report)

## 9. Hypothesis

- Write at least one testable hypothesis covering both:
  - Convergence rate
  - Final performance
  - e.g., "Backprop will converge in fewer evaluations than all population methods; PSO/DE will reach similar final error on small datasets but worse on larger ones"
- Decide in advance how each part will be measured
  - e.g., evaluations to reach X% of final loss; mean test error across the 10 folds
- Decide the statistical test you will use to accept/reject it

## 10. 5×2 Cross-Validation Harness

- Implement (or reuse) 5×2 CV splitting with the same folds as P3
- Wire up all 4 training methods (backprop, GA, DE, PSO) × 6 datasets
- Run the experiments
  - Population methods are slow: start long runs early
  - Run datasets in parallel if possible
- Collect and store results to file (don't just print)
  - Per-fold test scores
  - Convergence histories
  - Wall-clock times
  - Final weights if useful
- Optional: include the P3 autoencoder-based network results (compared to backprop only)

## 11. Results Analysis

- Aggregate results into tables (mean ± std per method per dataset)
- Generate convergence plots
  - Loss vs. evaluations for each dataset, all 4 methods on the same axes
- Generate final-performance comparison figures across methods/datasets
- Statistical significance testing across the 5×2 folds
  - e.g., Dietterich's 5×2cv paired t-test or Alpaydin's 5×2cv F-test
- Compare runtime/computational cost of each method
- Tie results back to the hypothesis (accept/reject with evidence)

## 12. Report Writing (JMLR format, ≤15 pages + appendices)

- Title and authors
- Problem statement + testable hypothesis (convergence rate and final performance)
- Experimental approach / project design explanation
  - Architectures from P3, fitness function, budget, tuning procedure, 5×2 CV
- Algorithm explanations (conceptual, no code)
  - Backprop, GA, DE, PSO, plus the weight-vector encoding
- Results (tables/figures + explanation)
- Analysis and discussion
- Conclusion
- References
- Appendix: lessons learned
- Appendix: who-did-what breakdown

## 13. Final Checks

- Verify all math is typeset properly in LaTeX (e.g., the DE mutation and PSO velocity update equations)
- Verify figures are vector/high-quality, not screenshots
- Proofread against JMLR formatting requirements
- Confirm page limit (15 pages, excluding appendices)
- Make sure the writing is your own (TurnItIn checks for plagiarism and AI use)
- Export to PDF
- Submit to "P4 Paper" on Canvas before **December 11, 2026**
