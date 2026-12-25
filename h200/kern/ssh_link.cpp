// Optional Live Net ABI for two owner-only Unix sockets joined by relay.py.
// Only framing, IO and RTT probes live here. SSH handles host verification and encryption.
#include <arpa/inet.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <sys/uio.h>
#include <poll.h>
#include <unistd.h>
#include <fcntl.h>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <atomic>
#include <mutex>
#include <string>
#include <vector>
#ifdef __linux__
#include <sys/ioctl.h>
#include <linux/sockios.h>
#endif
using u32=uint32_t;
using u64=uint64_t;
using Clock=std::chrono::steady_clock;
struct LnInfo { u32 kind,id; u64 len,took_us; };
struct Header { u32 kind,len; };
constexpr u32 limit=8u<<20, ping=0xfffffffdu, pong=0xfffffffcu;
static u64 now() {
  return std::chrono::duration_cast<std::chrono::microseconds>(Clock::now().time_since_epoch()).count();
}
static void tuneSocket(int fd) {
  static constexpr int sizes[] = {512 << 10, 256 << 10, 128 << 10, 64 << 10};
  for (int opt : {SO_SNDBUF, SO_RCVBUF}) {
    for (int sz : sizes) {
      if (setsockopt(fd, SOL_SOCKET, opt, &sz, sizeof(sz)) == 0) break;
    }
  }
}
struct Link {
  int fd;
  mutable std::mutex tx;
  std::atomic<u64> rtt{0};
  std::atomic<bool> failed{false};
  u32 outgoing=0,incoming=0;
  u64 started=0,last_ping=0;
  Header head{};
  size_t nh=0,nb=0;
  std::vector<uint8_t> body;
  std::string bound;
  dev_t dev=0; ino_t ino=0;
  explicit Link(int s):fd(s) {
    fcntl(fd,F_SETFD,FD_CLOEXEC);
    timeval timeout{3,0};
    setsockopt(fd,SOL_SOCKET,SO_SNDTIMEO,&timeout,sizeof(timeout));
#ifdef __APPLE__
    int opt=1;
    setsockopt(fd,SOL_SOCKET,SO_NOSIGPIPE,&opt,sizeof(opt));
#endif
    tuneSocket(fd);
  }
  ~Link() {
    close(fd);
    struct stat st{};
    if(!bound.empty() && !lstat(bound.c_str(),&st) && S_ISSOCK(st.st_mode)
       && st.st_dev==dev && st.st_ino==ino) unlink(bound.c_str());
  }
  bool writeRecord(Header &h, const void* data, size_t n) {
    // Let the SSH bridge read the header and the payload together. A timeout
    // may complete only part of either iovec, even on a blocking Unix socket.
    iovec parts[] = {{&h, sizeof(h)}, {const_cast<void*>(data), n}};
    msghdr msg{};
    msg.msg_iov = parts;
    msg.msg_iovlen = n ? 2 : 1;
    while(msg.msg_iovlen) {
#ifdef MSG_NOSIGNAL
      ssize_t k=sendmsg(fd,&msg,MSG_NOSIGNAL);
#else
      ssize_t k=sendmsg(fd,&msg,0);
#endif
      if(k<0 && errno==EINTR) continue;
      if(k<=0) { failed=true; shutdown(fd,SHUT_RDWR); return false; }
      size_t sent = size_t(k);
      while(msg.msg_iovlen && sent >= msg.msg_iov->iov_len) {
        sent -= msg.msg_iov->iov_len;
        ++msg.msg_iov;
        --msg.msg_iovlen;
      }
      if(sent) {
        msg.msg_iov->iov_base = static_cast<uint8_t*>(msg.msg_iov->iov_base) + sent;
        msg.msg_iov->iov_len -= sent;
      }
    }
    return true;
  }
  u32 transmit(u32 kind,const void* bytes,u64 len) {
    if(len>limit||failed) return 0;
    Header h{htonl(kind),htonl(static_cast<u32>(len))};
    std::lock_guard<std::mutex> lock(tx);
    if(!writeRecord(h,bytes,len)) return 0;
    return ++outgoing;
  }
};
static bool address(const char* path,sockaddr_un &a) {
  if(!path || path[0]!='/' || strlen(path)>=sizeof(a.sun_path)) return false;
  auto dir=std::string(path);
  dir.resize(dir.rfind('/'));
  struct stat st{};
  if(lstat(dir.c_str(),&st)||!S_ISDIR(st.st_mode)||st.st_uid!=geteuid()||(st.st_mode&0077)) return false;
  a.sun_family=AF_UNIX;
  memcpy(a.sun_path,path,strlen(path)+1);
  return true;
}
static bool readable(int s,u64 wait_us) {
  pollfd p{s,POLLIN,0};
  int rc;
  do { rc=poll(&p,1,int((wait_us+999)/1000)); } while(rc<0 && errno==EINTR);
  return rc>0;
}
extern "C" {
Link* ln_listen(uint16_t) {
  auto path=getenv("FC_SOCKET");
  sockaddr_un a{};
  if(!address(path,a)) return nullptr;
  int fd=socket(AF_UNIX,SOCK_STREAM,0);
  if(fd<0) return nullptr;
  Link* l=new Link(fd);
  // Don't remove or replace an existing listener.
  if(bind(fd,reinterpret_cast<sockaddr*>(&a),sizeof(a))) { delete l; return nullptr; }
  struct stat st{};
  if(lstat(path,&st) || !S_ISSOCK(st.st_mode)) { delete l; return nullptr; }
  l->bound=path; l->dev=st.st_dev; l->ino=st.st_ino;
  if(chmod(path,0600)||listen(fd,4)) { delete l; return nullptr; }
  return l;
}
Link* ln_accept(Link* l,u64 ms) {
  if(!l||!readable(l->fd,ms*1000)) return nullptr;
  int fd=accept(l->fd,nullptr,nullptr);
  return fd<0 ? nullptr : new Link(fd);
}
Link* ln_connect(const char* url) {
  sockaddr_un a{};
  if(!url||strncmp(url,"unix:",5)||!address(url+5,a)) return nullptr;
  int fd=socket(AF_UNIX,SOCK_STREAM,0);
  if(fd<0) return nullptr;
  if(connect(fd,reinterpret_cast<sockaddr*>(&a),sizeof(a))) { close(fd); return nullptr; }
  auto l=new Link(fd);
  l->last_ping=now();
  l->transmit(ping,&l->last_ping,8);
  return l;
}
u32 ln_send(Link* l,u32 k,const uint8_t* d,u64 n) {return l && k<256 ? l->transmit(k,d,n):0;}
int32_t ln_recv(Link* l,uint8_t* buf,u64 cap,u64 wait_us,LnInfo* info) {
  if(!l||!buf||!info||l->failed) return -1;
  const auto end=now()+wait_us;
  // Keep partial frames across timeouts. The Live client receives on a single thread.
  for(;;) {
    if(now()-l->last_ping>2000000) {
      l->last_ping=now();l->transmit(ping,&l->last_ping,8);
    }
    bool header=l->nh<sizeof(Header);
    uint8_t* dst=header?reinterpret_cast<uint8_t*>(&l->head):l->body.data();
    size_t &pos=header?l->nh:l->nb;
    size_t need=header?sizeof(Header):l->body.size();
    if(pos<need) {
      ssize_t k=recv(l->fd,dst+pos,need-pos,MSG_DONTWAIT);
      if(!k) return -1;
      if(k<0) {
        if(errno==EINTR) continue;
        if(errno!=EAGAIN && errno!=EWOULDBLOCK) return -1;
        auto t=now();
        if(t>=end||!readable(l->fd,end-t)) return 0;
        continue;
      }
      if(header&&!pos) l->started=now();
      pos+=k;
      if(pos<need) continue;
    }
    if(header) {
      u32 len=ntohl(l->head.len);
      if(len>limit || (ntohl(l->head.kind)<256 && len>cap)) return -1;
      l->body.resize(len);
      continue;
    }
    const u32 kind=ntohl(l->head.kind);
    l->nh=l->nb=0;
    if(kind==ping || kind==pong) {
      if(need!=8) return -1;
      u64 t; memcpy(&t,l->body.data(),8);
      if(kind==ping) l->transmit(pong,&t,8);
      else if(t<=now()) l->rtt=now()-t;
      continue;
    }
    if(kind>=256||need>cap) return -1;
    if(need) memcpy(buf,l->body.data(),need);
    *info={kind,++l->incoming,need,now()-l->started};
    return 1;
  }
}
u64 ln_waiting(Link* l) {
  int n=0;
#ifdef __linux__
  if(l) ioctl(l->fd,SIOCOUTQ,&n);
#elif defined(SO_NWRITE)
  socklen_t sz=sizeof(n);
  if(l) getsockopt(l->fd,SOL_SOCKET,SO_NWRITE,&n,&sz);
#endif
  return n>0?n:0;
}
// A configured encoder budget in bytes/s. SSH does not expose the path's delivery rate.
u64 ln_rate(Link*) {
  const char* p=getenv("FC_ENCODER_MBPS");
  double mbps=p ? strtod(p,nullptr) : 24.;
  return u64((mbps>=1 && mbps<=500 ? mbps:24.)*125000.);
}
u64 ln_rtt_us(Link* l) {return l?l->rtt.load():0;}
int64_t ln_probe(const char*) {return -1;}
void ln_listener_close(Link* l) {delete l;}
void ln_close(Link* l) {delete l;}
} // extern "C"
