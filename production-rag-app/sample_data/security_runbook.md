# Northstar Labs | Security Runbook (fictional sample)

## Account access
Production access requires manager approval and approval from the security team. All production accounts must use multi-factor authentication (MFA).

## Incident escalation
A suspected credential leak is a Severity 1 incident. Contact the security on-call team immediately, then rotate the affected credentials and review access logs. Preserve incident evidence and do not publish secret values.

## Data retention
Application access logs are retained for 90 days. Backups are retained for 30 days. Retention extensions require written approval from the security team.

## Secrets management
Private API keys must be stored in an approved secret manager, not committed into source control. The security team reviews production access permissions every quarter.
