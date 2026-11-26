# Runpod REST v1 -> v2 mapping for `dancecap/remote.py`

Checked 2026-11-26. Sources: live read-only GETs against `https://api.runpod.io/v2` (all 200 unless noted), the
server's own OpenAPI spec (`GET https://api.runpod.io/v2/openapi.json`, "Runpod REST API 2.0.0"), and runpodctl v3.1.1
source (`internal/api/{client,pods,pods_v2,podcreate_v2,gpu,sshkeys,billing}.go`).

- `https://rest.runpod.io/v1` is NXDOMAIN. v2 base = `https://api.runpod.io/v2`. Auth: `Authorization: Bearer <key>`.
  A missing User-Agent is accepted now, but keep the explicit one (Cloudflare 1010 on urllib's default before).
- Errors are `application/problem+json`: `{"title","status","detail"[,"errors":[...],"code"]}`.
  Example: `GET /v2/pods/<bad id>` -> 404 `{"detail":"pod not found","status":404,"title":"Not Found"}`.
- v2 JSON uses short names (`image`, `disk`, `cost`, `status`, `gpu{}`, `cpu{}`, `mounts{}`). runpodctl v3 maps them back
  to the v1 names on its own output; a direct `rest()` caller gets the raw v2 names.
- runpodctl v2.15.0 (installed) today: `user`, `gpu list`, `ssh list-keys` work (GraphQL). `pod list/get/create/delete`
  fail (`dial tcp: lookup rest.runpod.io ... no such host`, `code: network_error`). `ssh info` reads pods, so it fails too.

## 1. Call sites

| remote.py site | today (v1 / runpodctl 2.15) | v2 replacement | notes |
|---|---|---|---|
| `_rest_create` (l.765) | `POST rest.runpod.io/v1/pods` | `POST /v2/pods` -> **201** Pod (or **202** QueuedPod only if `queue` is sent; don't send it) | Body fields renamed, see section 2. Retry table from the spec: 422 = bad body, never retry. 400 = rule break **or no capacity** (only `detail` says which). 402 = balance too low, stop. 403 = no pool access, skip. 409 = account GPU/vCPU tier limit. 429 = honour `Retry-After`. 5xx = may have created the pod (keep the name lookup). |
| `_create_option` runpodctl path (l.849) `pod create ...` | runpodctl -> v1 | `POST /v2/pods` (same as above), or runpodctl v3 `pod create` | v3 flags: `--gpu-id --cloud-type --container-disk-in-gb --ports --data-center-ids --network-volume-id --volume-mount-path`. Its output keeps the v1 names (`id, costPerHr, desiredStatus, ...`). |
| `_wait_running` (l.1130) `pod get <id>` | runpodctl -> `GET v1/pods/{id}` | `GET /v2/pods/{id}` -> 200 Pod | Read `status` (not `desiredStatus`), `ssh.direct.{host,port}`, `runtime.ports[].{private,public,ip,type}`. **Only the single-pod GET fills `runtime` and `ssh.direct`.** |
| `_pod_ssh` (l.464) `ssh info <id>` | runpodctl (pods via v1) | none needed: `GET /v2/pods/{id}` -> `ssh.direct.host` / `ssh.direct.port` | v3 `ssh info` output is `{id,name,ip,port,ssh_command,ssh_key}` built from `runtime.ports` (private 22, tcp, public IP not in 10/8, 172.16/12, 192.168/16, 100.64/10). |
| `listed_pods` (l.1184), `cleanup_orphans` (l.1341) `pod list` | runpodctl -> `GET v1/pods` (a list) | `GET /v2/pods[?cursor=..&limit=..]` -> `{"pagination":{"hasNextPage":bool,"nextCursor":str\|null},"pods":[Pod...]}` | Paginated (cap 1000 by default): follow `nextCursor` until `hasNextPage` false. In the list `runtime` is null and `ssh.direct` is null. Cluster pods are left out unless `includeClusterPods=true`. Server-side filters only by tags (`filters`); name/gpu filters are client-side. Live today: `{"pagination":{"hasNextPage":false,"nextCursor":null},"pods":[]}`. |
| `_delete` (l.1205) `pod delete <id>` | runpodctl -> `DELETE v1/pods/{id}` | `DELETE /v2/pods/{id}` -> **204, no body** | 404 body `{"detail":"pod not found",...}` (matches `_NOT_FOUND` "not found"). 409 = pod belongs to a cluster. Stop instead of delete: `POST /v2/pods/{id}/action {"action":"stop"}` (actions: start, stop, restart, terminate). |
| `cpu_offers` (l.666) | `GET /v2/catalog/cpus?include=AVAILABILITY&product=POD&vcpuCount=N` | unchanged (already v2) | Live row: `{"id":"cpu3c","name":"Compute-Optimized","group":"CPU3","availability":"HIGH","dataCenters":[{"id":"EU-CZ-1","name":"EU-CZ-1","availability":"HIGH"},...],"price":{"securePerVcpu":0.03,"serverlessPerVcpu":0.036},"ramGbPerVcpu":2,"vcpu":{"min":2,"max":32}}`. `vcpuCount` must be a power of two. |
| `gpu_list` (l.1331) `gpu list` | runpodctl 2.15 (GraphQL, **still works**) -> rows `{gpuId, displayName, memoryInGb, secureCloud, communityCloud, securePricePerHr, communityPricePerHr, stockStatus, available, dataCenterAvailability:[{dataCenterId, stockStatus}]}` | `GET /v2/catalog/gpus?include=AVAILABILITY&product=POD` -> `{"gpus":[...]}`, one page, no pagination | Renames in section 3. Extra filters: `cloud`, `count`, `countryCodes`, `minCudaVersion`, `cudaVersions`, `minRamPerGpu`, `minVcpuCountPerGpu`. runpodctl v3 `gpu list` outputs `id, displayName, memoryInGb, secureCloud, communityCloud, securePrice, communityPrice` (**not** `gpuId`/`*PricePerHr`), plus `stockStatus` ("High"/"Medium"/"Low"), `available`, and `dataCenterAvailability`. |
| `balance_cap` (l.152), `status` (l.1373) `user` | runpodctl 2.15 -> GraphQL `myself{clientBalance currentSpendPerHr spendLimit ...}` (**still works**) | `GET /v2/billing/balance` -> `{"balanceAmount":22.617,"billingMode":"PREPAID"}` + `GET /v2/account/limits` -> `{"spendRate":{"current":0.015,"limit":80},"serverlessWorkers":{"limit":10}}` | So `clientBalance`=`balanceAmount`, `currentSpendPerHr`=`spendRate.current`, `spendLimit`=`spendRate.limit`. `GET /v2/account` gives only `{id,email}`. runpodctl v3 `user` still uses GraphQL `https://api.runpod.io/graphql` (works live today, same values). `/v2/user`, `/v2/me`, `/v2/account/balance` are 404. |
| `ensure_ssh_key` (l.326) `ssh list-keys` | runpodctl 2.15 (GraphQL, works) -> `{"keys":[{name,type,key,fingerprint}]}` | `GET /v2/account/ssh-keys` -> `{"keys":["ssh-ed25519 AAAA... dancecap-runpod", ...]}` | v2 gives plain authorized_keys lines. The `pub.split()[1] in json.dumps(keys)` check works on both shapes. |
| `ensure_ssh_key` (l.329) `ssh add-key --key-file` | runpodctl -> GraphQL | `PUT /v2/account/ssh-keys {"keys":[...full list...]}` | **Replaces the whole list** (read, append, PUT). Every entry must match `^(ssh\|ecdsa\|sk)-\S+ \S+( .*)?$`, or the whole PUT is rejected. runpodctl v3 `ssh add-key` does the read-modify-write. Not exercised (write). |
| `rest()` base (l.713) | `REST = "https://rest.runpod.io/v1"` | `REST = "https://api.runpod.io/v2"` (= `REST_V2`) | Paths stay `/pods`, `/pods/{id}`. A 204 gives an empty body (already handled: `{}`). |

## 2. Pod create body (v1 -> v2)

v2 `CreatePodRequest`: `name` (required), exactly one of `gpu` / `cpu`, `image` (required unless `templateId`).

| v1 field (remote.py / farm/pods.py) | v2 field | notes |
|---|---|---|
| `name` | `name` | required in v2 |
| `imageName` | `image` | |
| `cloudType` "SECURE"/"COMMUNITY" | `cloud` "SECURE"/"COMMUNITY" | default SECURE |
| `computeType` "GPU"/"CPU" | *(gone)*: send `gpu{}` or `cpu{}` | |
| `gpuTypeIds: [id]` + `gpuCount: 1` | `gpu: {"id": id, "count": 1}` | **One GPU type per create.** No list and no fallback: try candidates one at a time. |
| `minRAMPerGPU` | `gpu.minRamPerGpu` (int GB) | placement filter |
| `minVCPUPerGPU` | `gpu.minVcpuCountPerGpu` (int) | placement filter |
| (cuda) | `gpu.minCudaVersion` "12.8" / `gpu.allowedCudaVersions` | |
| `cpuFlavorIds: [fl]` + `vcpuCount: n` | `cpu: {"id": fl, "vcpuCount": n}` | One flavor per create. n is a power of two, inside the flavor's `vcpu.min..max`. |
| `containerDiskInGb` | `disk` | |
| `volumeInGb: 0` | omit `mounts.persistent` | a persistent volume is at least 10 GB: `mounts.persistent {"size","path"}`. A CPU pod cannot have one. |
| `networkVolumeId` + `volumeMountPath` | `mounts: {"network": [{"volumeId": id, "path": "/hmvol"}]}` | `path` is required (no default). Same data center as the pod. |
| `dataCenterIds` | `dataCenterIds` | same name. 400/422 on an unknown id, as with v1. |
| `ports: ["22/tcp"]` | `ports: ["22/tcp"]` | same. `ssh.direct` exists only with 22/tcp. |
| `env` (object) | `env` (object) | same |
| `dockerStartCmd` / `dockerArgs` | `cmd` (array), `entrypoint` (array), or `args` (one raw string) | `args` is what `cmd`/`entrypoint` encode into. Send one form. |
| `supportPublicIp: true` (COMMUNITY) | **no v2 field** | A community pod gets `ssh.direct` only if its host has a public IP. Check `ssh.direct` and fall back to the next option: `_wait_running` gives up 90 s after RUNNING with no `ssh.direct`, and at once on ERROR. |
| `interruptible` (spot) | **no v2 field** | v2 has no spot pods. runpodctl v3 prints `podType` as RESERVED for every pod. |
| `volumeMountPath` (no volume) | n/a | |
| `templateId` | `templateId` | |
| (new) | `startSsh: true` | Injects `PUBLIC_KEY` from the account's registered keys (runpodctl v3 `--ssh`, default on). **Required**: the default is false, and without it the pod has no authorized key even when `ssh.direct` is set. `runpod_v2.create_body` and `rest()` always send it. |

## 3. Response fields (v1 / runpodctl -> raw v2)

| read by dancecap | v2 Pod field | notes |
|---|---|---|
| `id` | `id` | |
| `name` | `name` | |
| `desiredStatus` | `status` | enum `PROVISIONING, STARTING, RUNNING, EXITED, ERROR, TERMINATED`. runpodctl v3 maps PROVISIONING/STARTING/RUNNING -> "RUNNING" and passes the others through. Add `ERROR` to `GONE_STATUSES`. |
| `costPerHr` | `cost` | USD/h. Returned in every status (also EXITED). |
| `imageName` | `image` | |
| `containerDiskInGb` | `disk` | |
| `gpuTypeId` / `machine.gpuTypeId` | `gpu.id` | `gpu` is absent on CPU pods |
| `gpuCount` | `gpu.count` | |
| `vcpuCount`, `memoryInGb` / `machine.*` (`_machine`) | `gpu.vcpuCount`, `gpu.memory` (GPU pod); `cpu.vcpuCount`, `cpu.memory` (CPU pod) | totals for the pod. v2 has **no `machine` block**: no host id, no `podHostId`, and no host public IP outside the ports. |
| `machine.dataCenterId` / `dataCenterId` | `dataCenterId` | |
| secure / community | `cloud` | "SECURE" / "COMMUNITY" |
| `networkVolumeId`, `volumeMountPath` | `mounts.network[0].volumeId`, `.path` | |
| `volumeInGb` | `mounts.persistent.size` | |
| `publicIp` + `portMappings{"22": N}` | `ssh.direct.host` + `ssh.direct.port` | Single-pod GET only. null until 22/tcp is published. It can also be set on a stopped pod, so check `status == RUNNING` too. |
| `runtime.ports[].{ip,privatePort,publicPort,isIpPublic,type}` | `runtime.ports[].{ip,private,public,type}` | No `isIpPublic`: treat it as public when `public` is set and `ip` is not RFC1918 or 100.64/10. `runtime` is null unless RUNNING and is always null in the list. |
| `runtime.uptimeInSeconds` / `uptimeSeconds` | `runtime.uptime` | |
| `lastStatusChange`, `lastStartedAt` | `startedAt` (RFC 3339, null if never started), `createdAt` | `pipeline/runpod_view.py` reads `lastStartedAt`. |
| `interruptible`, `podType` | n/a | |
| (new) | `ssh.proxy.{host,port,username,command}`, `actions[]`, `cudaVersion`, `locked`, `template`, `globalNetworking` | |

GPU catalog (`gpu_list` consumers: `stock_in`, `gpu_price`, `gpu_table`, `farm/pods.py`):

| runpodctl 2.15 `gpu list` | v2 `/catalog/gpus` | runpodctl v3 `gpu list` |
|---|---|---|
| `gpuId` | `id` | `id` |
| `displayName` | `name` | `displayName` |
| `memoryInGb` | `memory` | `memoryInGb` |
| `secureCloud` / `communityCloud` | `secure` / `community` | same as 2.15 |
| `securePricePerHr` / `communityPricePerHr` | `price.secure` / `price.community` (+ `price.serverless`) | `securePrice` / `communityPrice` |
| `stockStatus` "High"/"Medium"/"Low" | `availability` "HIGH"/"MEDIUM"/"LOW"/"NONE" | "High"/"Medium"/"Low"/"" (best of top level and data centers) |
| `dataCenterAvailability[].{dataCenterId, stockStatus}` | `dataCenters[].{id, name, availability}` | `dataCenterAvailability[].{dataCenterId, stockStatus}` (no stock = "none") |
| n/a | `pool`, `manufacturer`, `maxCount{secure,community}`, `minRam`, `minVcpuCount`, `cudaVersions[{version,available}]` | |

Live v2 row: `{"id":"NVIDIA A100 80GB PCIe","name":"A100 PCIe","manufacturer":"NVIDIA","memory":80,"pool":"AMPERE_80",
"secure":true,"community":true,"price":{"community":1.19,"secure":2.09,"serverless":2.99},"maxCount":{"community":6,"secure":8},
"minRam":236,"minVcpuCount":31,"availability":"LOW","dataCenters":[{"availability":"LOW","id":"CA-MTL-3","name":"CA-MTL-3"}],
"cudaVersions":[{"available":false,"version":"12.4"},{"available":true,"version":"13.2"}]}`

## 4. Answers

- **User / balance / spend:** on v2. `GET /v2/billing/balance` (`balanceAmount`, `billingMode`) plus `GET /v2/account/limits`
  (`spendRate.current` = spend/h, `spendRate.limit` = spend limit). GraphQL `myself{clientBalance currentSpendPerHr spendLimit}`
  at `https://api.runpod.io/graphql` also still works (same values live), and runpodctl v3 `user` still uses it.
  Per-pod spend history: `GET /v2/billing/pods?bucketSize=day[&podId=]` -> `{metadata{totals{totalAmount,gpuAmount,cpuAmount,diskAmount}},records[{podId,startTime,endTime,totalAmount,...}]}`.
- **SSH keys:** on v2. `GET`/`PUT /v2/account/ssh-keys` with `{"keys":[line,...]}`. PUT replaces the full list.
- **Minimal migration options:** (a) set `REST` to the v2 base, rewrite the `_rest_create` body and pod-record readers to the
  v2 names, and replace the `pod get/list/delete` and `ssh info` runpodctl calls with `rest()`. `user`, `gpu list` and
  `ssh list-keys/add-key` can stay on runpodctl 2.15 (GraphQL) for now, or move to the v2 routes above.
  (b) Upgrade runpodctl to v3.1.1. It keeps the v1 names on output for pods, but `gpu list` renames `gpuId` -> `id` and
  `*PricePerHr` -> `*Price`, and the create flags have no host-minimum options (use the REST create for those).
