output "url" {
  description = "Address of the API. It can take a few minutes to answer after the first apply."
  value       = aws_ecs_express_gateway_service.api.ingress_paths
}
