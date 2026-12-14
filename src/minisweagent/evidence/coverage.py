"""Bounded line chunks with full-file identities, including files above the old 64 KiB cutoff."""

import json
import shlex
import time

from minisweagent.evidence.core import Evidence, digest, words


COVERAGE_SCRIPT = r'''
import ast,hashlib,json,pathlib,re,subprocess
r=pathlib.Path.cwd().resolve();terms=set(TERMS);priority=set(PRIORITY)
names=subprocess.run(['git','ls-files','--cached','--others','--exclude-standard','-z','--','*.py'],check=True,capture_output=True).stdout.decode().split('\0')
names=sorted(set(filter(None,names)),key=lambda n:(n not in priority,-sum(t in n.lower() for t in terms),n))
metadata={};chunks=[];used=0;hashed=0
for n in names:
 p=r/n
 if p.is_symlink() or not p.is_file() or r not in p.resolve().parents or any(x.startswith('.') for x in p.relative_to(r).parts):continue
 st=p.stat();m={'size':st.st_size,'mtime_ns':st.st_mtime_ns,'sha256':None,'coverage':'metadata_only'};metadata[n]=m
 if st.st_size>2097152 or hashed+st.st_size>50331648:continue
 raw=p.read_bytes();hashed+=len(raw);m['sha256']=hashlib.sha256(raw).hexdigest()
 if used>=1048576:continue
 text=raw.decode('utf-8',errors='replace');lines=text.splitlines();ranges=[]
 if st.st_size<=65536 and (n in priority or set(re.findall(r'[a-z_][a-z_0-9]{2,}',n.lower()))&terms):ranges=[(1,len(lines))]
 else:
  for i,line in enumerate(lines):
   if set(re.findall(r'[a-z_][a-z_0-9]{2,}',line.lower()))&terms:ranges.append((max(1,i-8),min(len(lines),i+24)))
  if n in priority:ranges.insert(0,(1,min(50,len(lines))))
 merged=[]
 for a,b in sorted(ranges):
  if merged and a<=merged[-1][1]+1:merged[-1]=(merged[-1][0],max(b,merged[-1][1]))
  else:merged.append((a,b))
 file_used=0
 for a,b in merged:
  for lo in range(a,b+1,100):
   hi=min(b,lo+99);content='\n'.join(lines[lo-1:hi]);cost=len(content.encode())
   if file_used+cost>65536 or used+cost>1048576:continue
   chunks.append({'path':n,'start':lo,'end':hi,'content':content,'version':m['sha256']});file_used+=cost;used+=cost
 if file_used:m['coverage']='chunked';m['selected_bytes']=file_used
print(json.dumps({'metadata':metadata,'chunks':chunks,'bytes_hashed':hashed,'bytes_selected':used}))
'''


class CoverageRepository:
    def __init__(self, environment):
        self.environment = environment
        self.calls = 0
        self.seconds = 0.0
        self.cache_key = None
        self.data = {"metadata": {}, "chunks": []}

    def collect(self, issue: str, messages: list[dict]) -> dict:
        revision = self.environment.ledger.revision
        # Issue and edited paths are stable within a version; traces from the newest tools also guide coverage.
        recent = "\n".join(str(m.get("content", ""))[-3000:] for m in messages[-4:])
        import re

        paths = set(re.findall(r"(?:[\w.-]+/)*[\w.-]+\.py\b", issue + "\n" + recent))
        paths.update(self.environment.ledger.modified)
        key = (revision, tuple(sorted(paths)))
        if key == self.cache_key:
            return self.data
        script = COVERAGE_SCRIPT.replace("TERMS", repr(sorted(words(issue)))).replace("PRIORITY", repr(sorted(paths)))
        started = time.monotonic()
        result = self.environment.execute_internal({"command": "python3 -c " + shlex.quote(script)})
        self.calls += 1
        self.seconds += time.monotonic() - started
        if result["returncode"]:
            raise RuntimeError("Coverage scan failed: " + result["output"][-1000:])
        self.data = json.loads(result["output"])
        self.cache_key = key
        return self.data

    def candidates(self) -> list[Evidence]:
        return [Evidence(digest(json.dumps(c, sort_keys=True))[:16], "repository",
                         f"repo:{c['path']}:{c['start']}-{c['end']}:{c['version']}",
                         "\n".join(f"{i}: {line}" for i, line in enumerate(c["content"].splitlines(), c["start"])),
                         file_path=c["path"], line_range=(c["start"], c["end"]), file_version=c["version"])
                for c in self.data["chunks"]]
