# 03_lasso.R
# LASSO feature selection using glmnet, as described in the Methods section.

library(glmnet)
library(survival)


fit_lasso <- function(df_input, dependent_variable, features,
                      time_variable = NULL, method = "binomial") {

  # 1) Remove missing values and coerce to numeric (preserving column names)
  if (method == 'cox') {
    mydata <- na.omit(df_input[c(dependent_variable, features, time_variable)])
  } else {
    mydata <- na.omit(df_input[c(dependent_variable, features)])
  }
  orig_colnames <- colnames(mydata)
  mydata <- as.data.frame(lapply(mydata, as.numeric))
  colnames(mydata) <- orig_colnames

  # 2) Validate input
  if (length(features) < 2) stop('LASSO requires at least two features.')
  label_come <- unique(mydata[, dependent_variable])
  if (method == 'binomial' && length(label_come) != 2) stop('binomial outcome must be binary.')
  if (method == 'multinomial' && length(label_come) <= 2) stop('multinomial outcome requires >2 classes.')

  # 3) Cox: univariate pre-filter (P < 0.05)
  p_value <- 0.05
  if (method == 'cox') {
    bt <- function(v) paste0('`', gsub('`', '', v, fixed = TRUE), '`')
    p_list <- sapply(features, function(ft) {
      formula <- paste0('Surv(', bt(time_variable), ',', bt(dependent_variable), ')~', bt(ft))
      fit_cox <- coxph(as.formula(formula), data = mydata, ties = "breslow")
      summary(fit_cox)$coefficients[, 'Pr(>|z|)']
    })
    fea <- features[sapply(features, function(ft) any(p_list[[ft]] < p_value, na.rm = TRUE))]
    if (length(fea) < 2) fea <- features

    x <- data.matrix(mydata[, fea])
    y <- data.matrix(Surv(as.double(mydata[, time_variable]),
                          as.double(mydata[, dependent_variable])))
  } else {
    x <- data.matrix(mydata[, features])
    y <- data.matrix(mydata[, dependent_variable])
  }

  # 4) Fit glmnet and cross-validated model
  if (method != 'multinomial') {
    f1 <- glmnet(x, y, family = method, nlambda = 100, alpha = 1)
    cvfit <- cv.glmnet(x, y, family = method)
  } else {
    f1 <- glmnet(x, y, family = method, nlambda = 100, alpha = 1,
                 type.multinomial = "grouped")
    cvfit <- cv.glmnet(x, y, family = method, type.multinomial = "grouped")
  }

  # 5) Extract coefficients at lambda.min / lambda.1se
  s1 <- cvfit$lambda.min
  s2 <- cvfit$lambda.1se
  mod1 <- coef(cvfit$glmnet.fit, s = s1, exact = FALSE)
  mod2 <- coef(cvfit$glmnet.fit, s = s2, exact = FALSE)

  extract_selected <- function(mod, multi) {
    if (!multi) {
      mat <- as.matrix(mod)
      sel <- rownames(mat)[which(mat[, 1] != 0)]
    } else {
      sel <- unique(unlist(lapply(mod, function(z) {
        mat <- as.matrix(z)
        rownames(mat)[which(mat[, 1] != 0)]
      })))
    }
    setdiff(sel, '(Intercept)')
  }

  list(
    model = f1,
    cvfit = cvfit,
    lambda_min = s1,
    lambda_1se = s2,
    selected_min = extract_selected(mod1, method == 'multinomial'),
    selected_1se = extract_selected(mod2, method == 'multinomial')
  )
}

# Coefficient path: plot(f1, xvar = "lambda", label = TRUE)
# Cross-validation curve: plot(cvfit) with vertical lines at log(lambda.min)/log(lambda.1se)
