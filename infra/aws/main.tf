# ECS Express Mode creates the cluster, load balancer, HTTPS address and scaling rules itself.
# It pulls the public image from GitHub's registry, so no AWS registry is needed.

locals {
  name = "churn-api"
}

data "aws_ssm_parameter" "api_key" {
  name            = var.api_key_parameter
  with_decryption = false # only its ARN is needed, so the key stays out of the state file
}

resource "aws_cloudwatch_log_group" "api" {
  name              = "/ecs/${local.name}"
  retention_in_days = 14
}

# ---------------------------------------------------------------- roles

data "aws_iam_policy_document" "assume_execution" {
  statement {
    actions = ["sts:AssumeRole"]
    principals {
      type        = "Service"
      identifiers = ["ecs-tasks.amazonaws.com"]
    }
  }
}

data "aws_iam_policy_document" "assume_infrastructure" {
  statement {
    actions = ["sts:AssumeRole"]
    principals {
      type        = "Service"
      identifiers = ["ecs.amazonaws.com"]
    }
  }
}

# Starts the container: pulls the image, writes logs and reads the API key.
resource "aws_iam_role" "execution" {
  name               = "${local.name}-execution"
  assume_role_policy = data.aws_iam_policy_document.assume_execution.json
}

resource "aws_iam_role_policy_attachment" "execution" {
  role       = aws_iam_role.execution.name
  policy_arn = "arn:aws:iam::aws:policy/service-role/AmazonECSTaskExecutionRolePolicy"
}

data "aws_iam_policy_document" "read_api_key" {
  statement {
    actions   = ["ssm:GetParameters"]
    resources = [data.aws_ssm_parameter.api_key.arn]
  }
}

resource "aws_iam_role_policy" "read_api_key" {
  name   = "read-api-key"
  role   = aws_iam_role.execution.id
  policy = data.aws_iam_policy_document.read_api_key.json
}

# Lets ECS create and remove the load balancer, security groups and scaling rules.
resource "aws_iam_role" "infrastructure" {
  name               = "${local.name}-infrastructure"
  assume_role_policy = data.aws_iam_policy_document.assume_infrastructure.json
}

resource "aws_iam_role_policy_attachment" "infrastructure" {
  role       = aws_iam_role.infrastructure.name
  policy_arn = "arn:aws:iam::aws:policy/service-role/AmazonECSInfrastructureRoleforExpressGatewayServices"
}

# ---------------------------------------------------------------- service

resource "aws_ecs_express_gateway_service" "api" {
  service_name            = local.name
  execution_role_arn      = aws_iam_role.execution.arn
  infrastructure_role_arn = aws_iam_role.infrastructure.arn
  health_check_path       = "/ready"

  # The smallest size: a quarter of a CPU and 512 MB.
  cpu    = "256"
  memory = "512"

  primary_container {
    image          = var.image
    container_port = 8000

    aws_logs_configuration {
      log_group         = aws_cloudwatch_log_group.api.name
      log_stream_prefix = "api"
    }

    secret {
      name       = "API_KEY"
      value_from = data.aws_ssm_parameter.api_key.arn
    }
  }

  scaling_target {
    min_task_count            = 1
    max_task_count            = 1 # the rate limit is counted per copy, so raise this with care
    auto_scaling_metric       = "AVERAGE_CPU"
    auto_scaling_target_value = 60
  }

  # On destroy, the service must go before the roles it uses to clean up after itself.
  depends_on = [
    aws_iam_role_policy.read_api_key,
    aws_iam_role_policy_attachment.execution,
    aws_iam_role_policy_attachment.infrastructure,
  ]
}

# ---------------------------------------------------------------- budget

# This warns you. It doesn't stop anything: only `terraform destroy` ends the charges.
resource "aws_budgets_budget" "monthly" {
  name         = "${local.name}-monthly"
  budget_type  = "COST"
  limit_amount = var.monthly_budget_usd
  limit_unit   = "USD"
  time_unit    = "MONTHLY"

  dynamic "notification" {
    for_each = [50, 100]
    content {
      comparison_operator        = "GREATER_THAN"
      notification_type          = "ACTUAL"
      threshold                  = notification.value
      threshold_type             = "PERCENTAGE"
      subscriber_email_addresses = [var.alert_email]
    }
  }
}
