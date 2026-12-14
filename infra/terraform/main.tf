# One EC2 instance running docker compose, plus a security group.
# Usage: terraform init && terraform apply -var 'ssh_key_name=my-key' -var 'admin_cidr=203.0.113.4/32'

terraform {
  required_version = ">= 1.5"
  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 5.0"
    }
  }
}

provider "aws" {
  region = var.region
}

variable "region" {
  type    = string
  default = "ap-south-1"
}

variable "instance_type" {
  description = "t3.large (8 GB) fits Postgres + API + embeddings; t3.medium works with a remote LLM only"
  type        = string
  default     = "t3.large"
}

variable "ssh_key_name" {
  description = "Name of an existing EC2 key pair"
  type        = string
}

variable "admin_cidr" {
  description = "Your IP in CIDR form; SSH is only open to it"
  type        = string
}

variable "repo_url" {
  type    = string
  default = "https://github.com/Maverick2204/MineGuard-AI.git"
}

data "aws_ami" "ubuntu" {
  most_recent = true
  owners      = ["099720109477"] # Canonical
  filter {
    name   = "name"
    values = ["ubuntu/images/hvm-ssd-gp3/ubuntu-noble-24.04-amd64-server-*"]
  }
}

resource "aws_security_group" "mineguard" {
  name        = "mineguard"
  description = "MineGuard AI: web UI public, SSH from admin only. API and DB are not exposed."

  ingress {
    description = "Web UI (nginx, proxies /api)"
    from_port   = 80
    to_port     = 80
    protocol    = "tcp"
    cidr_blocks = ["0.0.0.0/0"]
  }

  ingress {
    description = "SSH"
    from_port   = 22
    to_port     = 22
    protocol    = "tcp"
    cidr_blocks = [var.admin_cidr]
  }

  egress {
    from_port   = 0
    to_port     = 0
    protocol    = "-1"
    cidr_blocks = ["0.0.0.0/0"]
  }
}

resource "aws_instance" "mineguard" {
  ami                    = data.aws_ami.ubuntu.id
  instance_type          = var.instance_type
  key_name               = var.ssh_key_name
  vpc_security_group_ids = [aws_security_group.mineguard.id]

  root_block_device {
    volume_size = 30
    volume_type = "gp3"
    encrypted   = true
  }

  metadata_options {
    http_tokens = "required" # IMDSv2 only
  }

  # Installs Docker and clones the repo. Secrets (.env) are added by hand over SSH; see DEPLOY.md.
  user_data = <<-EOT
    #!/bin/bash
    set -euo pipefail
    apt-get update
    apt-get install -y ca-certificates curl git
    curl -fsSL https://get.docker.com | sh
    usermod -aG docker ubuntu
    sudo -u ubuntu git clone ${var.repo_url} /home/ubuntu/MineGuard-AI
  EOT

  tags = {
    Name = "mineguard-ai"
  }
}

output "public_ip" {
  value = aws_instance.mineguard.public_ip
}

output "url" {
  value = "http://${aws_instance.mineguard.public_ip}"
}
