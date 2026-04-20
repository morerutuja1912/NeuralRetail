# ADR-001: Feature Store Strategy

## Context
We need a system to manage features for ML models.

## Options
1. Feast Feature Store
2. Inline Feature Engineering

## Decision
We choose Inline Feature Engineering for simplicity.

## Reason
- No infrastructure needed
- Faster implementation
- Suitable for small-scale project

## Future Plan
Migrate to Feast for scalability.
