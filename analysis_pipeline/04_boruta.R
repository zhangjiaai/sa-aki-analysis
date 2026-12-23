# 04_boruta.R
# Boruta feature selection, as described in the Methods section.

library(Boruta)


boruta_select <- function(df_input, dependent_variable, independent_variable,
                          max_runs = 100, num_trees = 500) {

  independent_variable <- setdiff(unique(independent_variable), dependent_variable)
  if (length(independent_variable) == 0) stop('Independent variables cannot be empty or duplicate the outcome.')
  if (!requireNamespace("ranger", quietly = TRUE)) stop('The ranger package is required.')

  data_all <- df_input[, c(dependent_variable, independent_variable)]
  formula <- paste0(dependent_variable, '~.')

  boruta_output <- Boruta(
    as.formula(formula),
    data = na.omit(data_all),
    maxRuns = max_runs,
    ntree = num_trees,
    getImp = Boruta::getImpRfZ,
    num.threads = max(1L, parallel::detectCores(logical = FALSE)),
    pValue = 0.05,
    mcAdj = TRUE,
    doTrace = 0
  )

  decision_idx <- match(independent_variable, names(boruta_output$finalDecision))
  decision_value <- as.character(boruta_output$finalDecision[decision_idx])

  list(
    output = boruta_output,
    confirmed = independent_variable[decision_value == 'Confirmed'],
    rejected = independent_variable[decision_value == 'Rejected'],
    tentative = independent_variable[decision_value == 'Tentative']
  )
}

# Importance plot: plot(boruta_output, las = 2, xlab = '', main = 'Variable Importance')
