# Running on AWS

Terraform for the same image Render runs: ECS Express Mode on Fargate, with a load balancer, an HTTPS
address from AWS, logs and a budget alert.

> **Status:** CI checks that this code is valid. It hasn't been applied to a real account yet, so read
> the plan carefully the first time.

> **This costs money from the moment you apply it**, even with no traffic, because the container and
> load balancer run all the time. Expect very roughly $1 a day; check the AWS pricing calculator. The
> budget only sends emails. It doesn't stop anything.

## Deploy

You need Terraform and an AWS account with the AWS CLI signed in.

1. Store an API key of at least 32 characters. It stays out of Terraform's state.

   ```bash
   aws ssm put-parameter --region eu-west-2 --name /churn-api/api-key --type SecureString --value "YOUR_KEY"
   ```

2. Create `terraform.tfvars` (git ignores it). The image digest is in the Deploy workflow's summary.

   ```hcl
   image       = "ghcr.io/babajide777/churn-api@sha256:..."
   alert_email = "you@example.com"
   ```

3. Look at the plan before you agree to it.

   ```bash
   terraform init
   terraform plan
   terraform apply
   ```

`terraform output url` shows the address. `/ready` should answer within a few minutes.

## Tear it down

```bash
terraform destroy
aws ssm delete-parameter --region eu-west-2 --name /churn-api/api-key
```

Then check the EC2 console, under Load Balancers, to make sure nothing is left running.

## Update

Change `image` to the new digest and run `terraform apply` again.

## Known limits

- State is kept on your computer. A team should use a remote backend.
- One copy runs, with no failover. The rate limit is counted per copy, so running more means moving it
  to something shared.
